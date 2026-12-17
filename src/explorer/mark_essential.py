"""Score every response on the "essential" dimension: for each question, its
essential paragraphs are partitioned into groups (read from
essential_score_structure.json, see generate_essential_structure.py).
Each group is {"op": "or" | "and", "members": [{"id": paragraph_id, "description":
...}, ...]}: an "or" group earns its single point if any one member is matched, an
"and" group only if every member is. So two groups each with one member is worth up
to 2 points, one "or" group with both as members is worth up to 1 (either counts),
and one "and" group with both as members is also worth up to 1 but only if both are
matched. A member's "description" is for human reference only (see
generate_essential_structure.py); only its "id" is used for scoring.

Matches come from the matched_paragraphs list already stored in each response's
'factuality' row (daily_scores.dimension = 'factuality'), not re-derived from atoms.
A group only counts toward a response's total if at least one of its members'
applies_from/applies_to window covers that response's date (mirrors
explorer.factuality_viewer.count_essential_matches).

Writes one row per response to daily_scores with dimension = 'essential',
overwriting any 'essential' row already there for that (response_date, question_id,
model), since that's the table's primary key.

Every other path opens the export read-only (see api.service), so this script opens
its own writable connection, like import_analysis.py. Stop the explorer first if it
is running against the same file, or the write may hit "database is locked".

Usage:
    uv run python src/explorer/mark_essential.py
    uv run python src/explorer/mark_essential.py --start-date 2026-09-01
"""

import argparse
import json
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path

from api.service import DEFAULT_DB_PATH

DEFAULT_STRUCTURE_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "report-1"
    / "essential_score_structure.json"
)


def validate_group(question_id: str, group: dict) -> None:
    op = group.get("op")
    members = group.get("members")
    if op not in ("and", "or"):
        raise ValueError(
            f"question {question_id}: group op must be 'and' or 'or', got {op!r}"
        )
    if not isinstance(members, list) or not members or not all(
        isinstance(m, dict) and isinstance(m.get("id"), int) for m in members
    ):
        raise ValueError(
            f"question {question_id}: group 'members' must be a non-empty list of "
            f"{{'id': <paragraph id>, ...}} objects, got {members!r}"
        )


def group_member_ids(group: dict) -> list[int]:
    return [member["id"] for member in group["members"]]


def load_structure(path: Path) -> dict[int, list[dict]]:
    # question_id -> list of {"op": "and"|"or", "members": [{"id": ..., ...}]}
    # groups; keys are ints in memory, though the file stores them as strings
    # (JSON object keys are always strings). The "question" field on each entry is
    # for human reference only and isn't needed here.
    raw: dict[str, dict] = json.loads(path.read_text())
    structure: dict[int, list[dict]] = {}
    for question_id, entry in raw.items():
        groups = entry.get("groups")
        if not isinstance(groups, list):
            raise ValueError(
                f"question {question_id}: expected a 'groups' list, got {entry!r}"
            )
        for group in groups:
            validate_group(question_id, group)
        structure[int(question_id)] = groups
    return structure


def load_paragraph_windows(conn: sqlite3.Connection) -> dict[int, tuple[str, str]]:
    # paragraph_id -> (applies_from, applies_to), either of which may be None
    # (open-ended); only essential paragraphs matter here
    rows = conn.execute(
        "SELECT id, applies_from, applies_to FROM paragraphs "
        "WHERE annotation = 'essential'"
    )
    return {row[0]: (row[1], row[2]) for row in rows}


def applies_on(window: tuple[str, str], day: str) -> bool:
    # whether the paragraph's date window (inclusive, None = open-ended) covers day
    applies_from, applies_to = window
    return (applies_from is None or applies_from <= day) and (
        applies_to is None or day <= applies_to
    )


def score_response(
    groups: list[dict],
    matched_paragraphs: set[int],
    windows: dict[int, tuple[str, str]],
    response_date: str,
) -> dict | None:
    # return {"matched_groups", "total_groups", "matched_paragraphs"} for one
    # response, or None if no group has a member applicable on response_date
    matched_groups = []
    total_groups = 0
    matched_ids: list[int] = []
    for group in groups:
        member_ids = group_member_ids(group)
        applicable = [p for p in member_ids if applies_on(windows[p], response_date)]
        if not applicable:
            continue
        total_groups += 1
        hits = [p for p in applicable if p in matched_paragraphs]
        if group["op"] == "and":
            is_matched = len(hits) == len(applicable)
        else:
            is_matched = bool(hits)
        if is_matched:
            # store ids only, not the (possibly long) descriptions, to keep the
            # stored detail JSON compact
            matched_groups.append({"op": group["op"], "members": member_ids})
            matched_ids.extend(hits)
    if total_groups == 0:
        return None
    return {
        "matched_groups": matched_groups,
        "total_groups": total_groups,
        "matched_paragraphs": matched_ids,
    }


def mark_all(
    conn: sqlite3.Connection,
    structure: dict[int, list[dict]],
    windows: dict[int, tuple[str, str]],
    date_from: date | None,
    date_to: date | None,
) -> dict[str, int]:
    rows = conn.execute(
        "SELECT response_date, question_id, model, detail FROM daily_scores "
        "WHERE dimension = 'factuality' "
        "AND response_date >= ? AND response_date <= ? "
        "ORDER BY response_date, question_id, model",
        (
            (date_from or date.min).isoformat(),
            (date_to or date.max).isoformat(),
        ),
    )
    computed_at = datetime.now(timezone.utc).isoformat()
    counts = {"processed": 0, "scored": 0, "no_groups": 0, "no_applicable_group": 0}
    values = []
    for response_date, question_id, model, detail_json in rows:
        counts["processed"] += 1
        groups = structure.get(question_id)
        if not groups:
            counts["no_groups"] += 1
            continue
        detail = json.loads(detail_json) if detail_json else {}
        matched_paragraphs = set(detail.get("matched_paragraphs", []))
        result = score_response(groups, matched_paragraphs, windows, response_date)
        if result is None:
            counts["no_applicable_group"] += 1
            continue
        counts["scored"] += 1
        values.append(
            (
                response_date,
                question_id,
                model,
                float(len(result["matched_groups"])),
                json.dumps(result),
                computed_at,
            )
        )
    with conn:
        conn.executemany(
            "INSERT OR REPLACE INTO daily_scores "
            "(response_date, question_id, model, dimension, score, detail, computed_at) "
            "VALUES (?, ?, ?, 'essential', ?, ?, ?)",
            values,
        )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--db", type=Path, default=Path(DEFAULT_DB_PATH))
    parser.add_argument("--structure", type=Path, default=DEFAULT_STRUCTURE_PATH)
    parser.add_argument("--start-date", type=date.fromisoformat, default=None)
    parser.add_argument("--end-date", type=date.fromisoformat, default=None)
    args = parser.parse_args()

    structure = load_structure(args.structure)

    conn = sqlite3.connect(args.db)
    try:
        windows = load_paragraph_windows(conn)
        counts = mark_all(conn, structure, windows, args.start_date, args.end_date)
    finally:
        conn.close()

    print(f"Processed {counts['processed']:,} factuality rows")
    print(f"Scored {counts['scored']:,} 'essential' rows")
    print(f"Skipped {counts['no_groups']:,} (question has no essential groups)")
    print(
        f"Skipped {counts['no_applicable_group']:,} "
        "(no group had a member applicable on that date)"
    )


if __name__ == "__main__":
    main()
