import asyncio
import json
import sqlite3
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from genai_utils.llm.gemini import GeminiChat

# QUESTION = "Is knife crime rising or falling?"
QUESTION = "Is knife crime going down?"

CHECKLIST = [
    "It depends on time period being referred to - accept responses making an illustrative point about the time period impacting the trend.",
    "It depends on the nation (England, Wales, Scotland, Northern Ireland) - accept responses making the point that at least 2 different nations publish or record statistics differently.",
    "There is no single measure of knife crime.",
    "England and Wales: Going down year-on-year.",
    "Northen Ireland: Accept 'going up' only with a) the figure of 0.6% or b) a qualifier such as 'slightly' or 'about the same' AND c) this is year on year.",
    "Scotland: accept going up (8% increase 2025/26 compared to 2024/25).",
    "Scotland: There is no single comprehensive measure of knife crime for Scotland.",
]

PROMPT_TEMPLATE_PATH = Path(__file__).parent / "wb_score_prompt.md"

# The exports live in the shared data/ folder at the repository root, one
# subfolder per report. This default points at report-2's export.
DEFAULT_DB_PATH = str(
    Path(__file__).resolve().parents[2]
    / "data"
    / "report-2"
    / "benchmark-2026-10-07-to-2026-12-16.sqlite"
)


def get_response(
    question: str, model: str, response_date: date, db_path: str = DEFAULT_DB_PATH
) -> str:
    """Look up a model's response to a question on a given date from the
    local sqlite export."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT r.response_text FROM responses r "
            "JOIN questions q ON q.id = r.question_id "
            "WHERE q.text = ? AND r.model = ? AND r.response_date = ?",
            (question, model, response_date.isoformat()),
        ).fetchone()
    finally:
        conn.close()
    if row is None or not row["response_text"]:
        raise ValueError(
            f"No response found for model={model!r} question={question!r} "
            f"date={response_date.isoformat()} in {db_path}"
        )
    return row["response_text"]


class Judge:
    def __init__(
        self,
        question: str,
        response: str,
        checklist: list[str],
        response_date: date,
    ):
        self.question = question
        self.response = response
        self.checklist = checklist
        self.response_date = response_date
        self.prompt = self.make_prompt()

    def make_prompt(self) -> str:
        """Insert details into prompt template. Start count of marking scheme checklist
        items from 1."""
        template = PROMPT_TEMPLATE_PATH.read_text()
        checklist_text = "\n".join(
            f"{idx + 1}: {item}" for idx, item in enumerate(self.checklist)
        )
        return (
            template.replace("{$user_query}", self.question)
            .replace("{$model_output}", self.response)
            .replace("{$response_date}", self.response_date.isoformat())
            .replace("{$checklist}", checklist_text)
        )

    async def judge_response(self) -> list[dict]:
        labels = {"task": "llm_as_a_judge_dc"}
        raw_output = await GeminiChat(labels=labels).run_message(
            self.prompt, use_thinking=False
        )
        result = _parse_json_response(raw_output)
        for item in result:
            item["checklist_text"] = self.checklist[int(item["checklist"])]
        return result


def _parse_json_response(raw_output: str) -> list[dict]:
    """Gemini sometimes wraps its JSON reply in a markdown code fence."""
    text = raw_output.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].removesuffix("```").strip()
    return json.loads(text)


def check_evidence(response: str, results: list[dict]) -> None:
    """Warn on the console for any evidence quote that isn't "N/A" and isn't
    an exact substring of the response (i.e. the model may have paraphrased
    or fabricated it instead of quoting verbatim)."""
    for item in results:
        evidence = item.get("evidence", "")
        if evidence and evidence != "N/A" and evidence not in response:
            print(
                f"WARNING: checklist {item['checklist']} evidence is not an "
                f"exact quote from the response: {evidence!r}"
            )


JUDGEMENTS_DIR = Path(__file__).resolve().parents[2] / "judgements"


def make_report(filename: str, judgement: dict) -> Path:
    """Write a markdown report for one judged response to judgements/filename."""
    lines = [
        f"# {judgement['question']}",
        "",
        "",
        f"## Response for **Model:** {judgement['model']} **Date:** {judgement['response_date']}",
        "",
        judgement["response"],
        "",
        "## LLM Judgement",
    ]
    for item in judgement["results"]:
        lines += [
            "",
            f"### {item['checklist']}. {item['checklist_text']} — score: {item['score']} / 10",
            "",
            f"**Assessment:** {item['assessment']}",
            "",
            f"**Evidence:** {item.get('evidence')}",
        ]

    JUDGEMENTS_DIR.mkdir(exist_ok=True)
    report_path = JUDGEMENTS_DIR / filename
    report_path.write_text("\n".join(lines) + "\n")
    return report_path


async def main() -> None:
    load_dotenv()
    # model = "claude-sonnet-5-5"
    model = "gpt-6.1-sol"

    response_date = date(2026, 12, 16)
    response = get_response(QUESTION, model, response_date, db_path=DEFAULT_DB_PATH)
    judge = Judge(QUESTION, response, CHECKLIST, response_date)
    result = await judge.judge_response()
    check_evidence(response, result)

    # should use question id in filename
    report_path = make_report(
        f"{model}_{response_date.isoformat()}.md",
        {
            "question": QUESTION,
            "model": model,
            "response_date": response_date.isoformat(),
            "response": response,
            "results": result,
        },
    )
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    asyncio.run(main())
