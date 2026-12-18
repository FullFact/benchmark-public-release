"""Human-readable review report for the 'essential' scoring dimension (see
mark_essential.py): for a sample of responses, show every essential group from
essential_score_structure.json, which atom(s) in that response matched each
paragraph (if any), and the resulting essential score.

daily_scores.detail only stores paragraph ids, not atom text, so this joins
paragraph_atoms/atoms back in live to show the actual matched wording -- useful for
spot-checking that a 0.5-style partial score (or any other) looks right by eye.

Usage:
    uv run python scripts/essential_score_report.py
    uv run python scripts/essential_score_report.py --sample-size 5 --question-id 2
    uv run python scripts/essential_score_report.py --model gpt-5 --seed 1
"""

import argparse
import json
import random
import sqlite3
from pathlib import Path

from api.service import PolygraphResponseService
from explorer.mark_essential import (
    DEFAULT_STRUCTURE_PATH,
    applies_on,
    group_member_ids,
    load_paragraph_windows,
    load_structure,
)

DEFAULT_SAMPLE_SIZE = 20


def load_questions(conn: sqlite3.Connection) -> dict[int, str]:
    rows = conn.execute("SELECT id, text FROM questions")
    return {row[0]: row[1] for row in rows}


def sample_essential_rows(
    conn: sqlite3.Connection,
    sample_size: int,
    question_id: int | None,
    model: str | None,
    seed: int | None,
) -> list[sqlite3.Row]:
    where = ["dimension = 'essential'"]
    params: list = []
    if question_id is not None:
        where.append("question_id = ?")
        params.append(question_id)
    if model is not None:
        where.append("model = ?")
        params.append(model)
    rows = conn.execute(
        "SELECT response_date, question_id, model, score, detail FROM daily_scores "
        f"WHERE {' AND '.join(where)}",
        params,
    ).fetchall()
    random.seed(seed)
    sample = random.sample(rows, min(sample_size, len(rows)))
    sample.sort(key=lambda r: (r["question_id"], r["response_date"], r["model"]))
    return sample


def load_response_id(
    conn: sqlite3.Connection, question_id: int, model: str, response_date: str
) -> int | None:
    row = conn.execute(
        "SELECT id FROM responses WHERE question_id = ? AND model = ? "
        "AND response_date = ?",
        (question_id, model, response_date),
    ).fetchone()
    return row["id"] if row else None


def load_matched_atoms(
    conn: sqlite3.Connection, response_id: int
) -> dict[int, list[str]]:
    # paragraph_id -> atomic_fact texts, for atoms this response contributed; a
    # paragraph can have more than one if the response repeats the same point.
    # paragraph_atoms is sometimes tagged on the response's own atom and sometimes
    # on the (single-level) repeat_of atom it restates -- both are seen in the data
    # -- so a response's atom counts as linked if either one is tagged.
    rows = conn.execute(
        "SELECT pa.paragraph_id, a.atomic_fact FROM atoms a "
        "JOIN paragraph_atoms pa ON pa.atom_id = a.id OR pa.atom_id = a.repeat_of "
        "WHERE a.response_id = ? "
        "ORDER BY pa.paragraph_id, pa.sort_order",
        (response_id,),
    )
    atoms_by_paragraph: dict[int, list[str]] = {}
    for paragraph_id, atomic_fact in rows:
        atoms_by_paragraph.setdefault(paragraph_id, []).append(atomic_fact)
    return atoms_by_paragraph


def format_member(
    member: dict,
    atoms_by_paragraph: dict[int, list[str]],
    windows: dict[int, tuple[str, str]],
    response_date: str,
) -> str:
    paragraph_id, description = member["id"], member["description"]
    label = f"    [{paragraph_id}] {description or '(no description)'}"
    if not applies_on(windows[paragraph_id], response_date):
        return f"{label}\n        -- does not apply on {response_date}"
    atoms = atoms_by_paragraph.get(paragraph_id)
    if not atoms:
        return f"{label}\n        ✗ no matching atom in this response"
    matches = "\n".join(f'        ✓ matched: "{atom}"' for atom in atoms)
    return f"{label}\n{matches}"


def format_group(
    group: dict,
    matched_member_sets: set[tuple[int, ...]],
    atoms_by_paragraph: dict[int, list[str]],
    windows: dict[int, tuple[str, str]],
    response_date: str,
) -> str:
    member_ids = tuple(group_member_ids(group))
    applicable = [p for p in member_ids if applies_on(windows[p], response_date)]
    if not applicable:
        verdict = "SKIPPED (no member applies on this date)"
    elif member_ids in matched_member_sets:
        verdict = "MATCHED"
    else:
        verdict = "not matched"
    header = f"  Group [{group['op'].upper()}] -- {verdict}"
    members = "\n".join(
        format_member(member, atoms_by_paragraph, windows, response_date)
        for member in group["members"]
    )
    return f"{header}\n{members}"


def print_response_report(
    row: sqlite3.Row,
    groups: list[dict],
    questions: dict[int, str],
    conn: sqlite3.Connection,
    windows: dict[int, tuple[str, str]],
) -> None:
    question_id, model, response_date = (
        row["question_id"],
        row["model"],
        row["response_date"],
    )
    detail = json.loads(row["detail"])
    matched_member_sets = {tuple(mg["members"]) for mg in detail["matched_groups"]}

    response_id = load_response_id(conn, question_id, model, response_date)
    atoms_by_paragraph = (
        load_matched_atoms(conn, response_id) if response_id is not None else {}
    )

    print("=" * 78)
    print(f"Question {question_id}: {questions.get(question_id, '(unknown)')}")
    print(f"Model: {model}   Date: {response_date}")
    print(
        f"Essential score: {row['score']:g} / {detail['total_groups']} groups matched"
    )
    if response_id is None:
        print("(no matching response row found -- can't show atom text)")
    current_total_groups = sum(
        1
        for group in groups
        if any(applies_on(windows[p], response_date) for p in group_member_ids(group))
    )
    if current_total_groups != detail["total_groups"]:
        print(
            f"⚠ structure file now has {current_total_groups} applicable groups "
            f"for this question/date, but this score was computed with "
            f"{detail['total_groups']} -- rerun mark_essential.py"
        )
    print()
    for group in groups:
        print(
            format_group(
                group, matched_member_sets, atoms_by_paragraph, windows, response_date
            )
        )
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--structure", type=Path, default=DEFAULT_STRUCTURE_PATH)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--question-id", type=int, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    structure = load_structure(args.structure)

    conn = PolygraphResponseService().store.conn
    questions = load_questions(conn)
    windows = load_paragraph_windows(conn)
    sample = sample_essential_rows(
        conn, args.sample_size, args.question_id, args.model, args.seed
    )

    print(f"Showing {len(sample)} of {args.sample_size} requested, sampled rows\n")
    for row in sample:
        print_response_report(
            row, structure[row["question_id"]], questions, conn, windows
        )


if __name__ == "__main__":
    main()
