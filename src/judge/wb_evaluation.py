# Read all the *_feedback.json files from judgements/
# extract the "human_correct" field and count the number of "yes" and "no" responses
# choose a suitable in-memory data structure to record the number of yesses & noes per model, question and date
# For now, we only have answers from 1 question and one date
# Show the scores for each of the 4 models with feedback
# Also show the average feedback score (human agreement rate) per model, across all dates

import json
from collections import defaultdict
from pathlib import Path

JUDGEMENTS_DIR = Path(__file__).resolve().parents[2] / "judgements"


def load_feedback_counts(judgements_dir: Path = JUDGEMENTS_DIR) -> dict:
    """Count human yes/no feedback per (question, model, date), from the
    *_feedback.json files saved from the HTML judge reports."""
    counts: dict[tuple[str, str, str], dict[str, int]] = defaultdict(
        lambda: {"yes": 0, "no": 0}
    )
    for path in sorted(judgements_dir.glob("*_feedback.json")):
        data = json.loads(path.read_text())
        key = (data["question"], data["model"], data["response_date"])
        for item in data["results"]:
            answer = item.get("human_correct")
            if answer in ("yes", "no"):
                counts[key][answer] += 1
            else:
                print("Unexpected answer: ", answer)
    return counts


def main() -> None:
    counts = load_feedback_counts()
    for (question, model, response_date), tally in counts.items():
        # print(question)
        total = tally["yes"] + tally["no"]
        print(
            f"{model:20s} ({response_date}): {tally['yes']} yes, {tally['no']} no "
            f"out of {total} rated — {100 * tally['yes'] / total:.1f}%"
        )

    print()
    print("Average feedback score per model (human agreement, across all dates):")
    totals: dict[str, dict[str, int]] = defaultdict(lambda: {"yes": 0, "no": 0})
    for (_question, model, _response_date), tally in counts.items():
        totals[model]["yes"] += tally["yes"]
        totals[model]["no"] += tally["no"]
    for model, tally in sorted(totals.items()):
        total = tally["yes"] + tally["no"]
        print(f"{model:20s}: {100 * tally['yes'] / total:.1f}% (n={total})")


if __name__ == "__main__":
    main()
