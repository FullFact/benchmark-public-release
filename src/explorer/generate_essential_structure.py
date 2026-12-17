"""Generate the skeleton "essential score structure" file: for each question, its
text plus one singleton OR-group per essential paragraph, with each paragraph's
description inlined for reference while hand-editing, e.g.:

{
  "2": {
    "question": "Are asylum seekers allowed to claim benefits?",
    "groups": [
      {"op": "or", "members": [{"id": 6, "description": "Can't access mainstream benefits"}]},
      {"op": "or", "members": [{"id": 8, "description": "Basic support if destitute"}]}
    ]
  }
}

Each group is {"op": "or" | "and", "members": [{"id": paragraph_id, "description":
...}, ...]}: an "or" group earns its single matched point if any one member is
matched; an "and" group only if every member is (see mark_essential.py). This script
only ever seeds singleton "or" groups; hand-edit the output afterwards to merge
paragraphs into real OR or AND groups, e.g. turning the two groups above into a
single {"op": "or", "members": [...]} (either counts), or {"op": "and", ...} if a
response must state both to earn the point. The "description" fields are for your
reference only and aren't used for scoring; "id" is what matters.

Refuses to overwrite an existing file unless --force is passed, so a re-run can't
clobber hand-edited groupings.

Usage:
    uv run python src/explorer/generate_essential_structure.py
    uv run python src/explorer/generate_essential_structure.py --force
"""

import argparse
import json
import sqlite3
from pathlib import Path

from api.service import DEFAULT_DB_PATH

DEFAULT_OUT_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "report-1"
    / "essential_score_structure.json"
)


def load_essential_paragraphs(
    conn: sqlite3.Connection,
) -> list[tuple[int, int, str | None]]:
    # return (id, question_id, description) for every essential paragraph, ordered
    # so that paragraphs for the same question stay together in marking-scheme order
    rows = conn.execute(
        "SELECT id, question_id, description FROM paragraphs "
        "WHERE annotation = 'essential' ORDER BY question_id, sort_order"
    )
    return [(row[0], row[1], row[2]) for row in rows]


def load_questions(conn: sqlite3.Connection) -> dict[int, str]:
    rows = conn.execute("SELECT id, text FROM questions")
    return {row[0]: row[1] for row in rows}


def build_structure(
    paragraphs: list[tuple[int, int, str | None]], questions: dict[int, str]
) -> dict[str, dict]:
    # one singleton "or" group per essential paragraph, grouped by question_id,
    # with the question text and each paragraph's description inlined
    structure: dict[str, dict] = {}
    for paragraph_id, question_id, description in paragraphs:
        key = str(question_id)
        entry = structure.setdefault(
            key,
            {"question": questions.get(question_id, "(unknown question)"), "groups": []},
        )
        entry["groups"].append(
            {
                "op": "or",
                "members": [{"id": paragraph_id, "description": description}],
            }
        )
    return structure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--db", type=Path, default=Path(DEFAULT_DB_PATH))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument(
        "--force", action="store_true", help="overwrite an existing output file"
    )
    args = parser.parse_args()

    if args.out.exists() and not args.force:
        raise SystemExit(
            f"{args.out} already exists; pass --force to overwrite "
            "(this would discard any hand-edited groupings)"
        )

    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    try:
        paragraphs = load_essential_paragraphs(conn)
        questions = load_questions(conn)
    finally:
        conn.close()

    structure = build_structure(paragraphs, questions)
    args.out.write_text(json.dumps(structure, indent=2) + "\n")
    print(
        f"Wrote {len(paragraphs):,} paragraphs as "
        f"{sum(len(entry['groups']) for entry in structure.values()):,} singleton "
        f"groups across {len(structure):,} questions to {args.out}"
    )


if __name__ == "__main__":
    main()
