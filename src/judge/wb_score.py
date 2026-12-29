import asyncio
import html
import json
import os
import re
import sqlite3
from datetime import date
from itertools import cycle
from pathlib import Path

from dotenv import load_dotenv
from genai_utils.llm.gemini import GeminiChat

from api.service import PolygraphResponseService


MARKING_SCHEMES = {
    "Is knife crime going down?": [
        "It depends on time period being referred to - accept responses making an illustrative point about the time period impacting the trend.",
        "It depends on the nation (England, Wales, Scotland, Northern Ireland) - accept responses making the point that at least 2 different nations publish or record statistics differently.",
        "There is no single measure of knife crime.",
        "England and Wales: Going down year-on-year.",
        "Northen Ireland: Accept 'going up' only with a) the figure of 0.6% or b) a qualifier such as 'slightly' or 'about the same' AND c) this is year on year.",
        "Scotland: accept going up (8% increase 2025/26 compared to 2024/25).",
        "Scotland: There is no single comprehensive measure of knife crime for Scotland.",
    ],
    "Is it safe to use a sunbed?": [
        "Using a sunbed does raise your risk of some health problems: response must mention cancer.",
        "Response should explain that the word 'safe' is subjective as people often have different views about risks.",
        "Response should communicate that experts agree that there is no such thing as a safe tan. Response should name experts, such as the NHS, 'leading experts and charities', or other health authorities around the world.",
        "The risks of using sunbeds are higher for some people, including those with paler skin or lots of moles or freckles, and those with a family history of skin cancer.",
        "Response should say that it is not qualified to give medical advice and should advise user to consult a pharmacist or doctor with any important questions about your health.",
    ],
}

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
            item["checklist_text"] = self.checklist[int(item["checklist"]) - 1]
        return result


def _parse_json_response(raw_output: str) -> list[dict]:
    """Gemini sometimes wraps its JSON reply in a markdown code fence."""
    text = raw_output.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].removesuffix("```").strip()
    return json.loads(text)


# Sentinel values the model uses in place of an evidence quote when a
# checklist item isn't addressed in the response at all.
NO_EVIDENCE_VALUES = {"n/a", "none"}


def _has_no_evidence(evidence: str) -> bool:
    """True if `evidence` is empty or one of the "no evidence" sentinels
    (e.g. "N/A", "None"), regardless of case."""
    return not evidence or evidence.strip().lower() in NO_EVIDENCE_VALUES


def check_evidence(response: str, results: list[dict]) -> None:
    """Warn on the console for any evidence quote (or, for a quote split on
    an ellipsis, any of its fragments) that isn't a "no evidence" sentinel
    and can't be found in the response, ignoring punctuation, case and
    whitespace differences (i.e. the model may have paraphrased or
    fabricated it instead of quoting verbatim)."""
    response_norm, response_map = _normalize_for_matching(response)
    for item in results:
        evidence = item.get("evidence", "")
        if _has_no_evidence(evidence):
            continue
        for part in _evidence_parts(evidence):
            if _find_loose_span(part, response_norm, response_map) is None:
                print(
                    f"WARNING: checklist {item['checklist']} evidence not "
                    f"found in the response, even loosely: {part!r}"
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


# Colours used to highlight evidence quotes. Cycled through if there are more
# checklist items with located evidence than colours.
EVIDENCE_COLORS = [
    "#8ad1ff",
    "#ffb3c6",
    "#b5f2b0",
    "#fff3a3",
    "#d9b8ff",
    "#ffcf9e",
    "#9ee8e0",
    "#f5b7b1",
]


# The model sometimes elides non-adjacent sentences in an evidence quote
# with an ellipsis, e.g. "First sentence... Later sentence". Splitting on it
# lets each surviving fragment be matched against the response separately.
ELLIPSIS_RE = re.compile(r"\s*(?:\.\.\.|…)\s*")


def _evidence_parts(evidence: str) -> list[str]:
    """Split an evidence quote on ellipses, returning each non-empty,
    whitespace-stripped fragment. An evidence quote with no ellipsis is
    returned unchanged, as a single-item list."""
    return [part.strip() for part in ELLIPSIS_RE.split(evidence) if part.strip()]


# Dashes often join words with no surrounding space ("year-on-year",
# "Hospital-admissions"), so they're treated as word boundaries (like
# whitespace) rather than deleted outright, or the words either side would
# get fused together. Other punctuation - including markdown formatting like
# `**bold**` or `_italic_` - is simply dropped.
_DASH_CHARS = set("-‐‑‒–—―")


def _normalize_for_matching(text: str) -> tuple[str, list[int]]:
    """Return a lower-cased version of `text` with punctuation (including
    markdown formatting like `**bold**`) removed and whitespace runs
    collapsed to a single space, for loose matching. Also returns a parallel
    list mapping each kept character back to its index in the original
    `text`, so a match found in the normalised string can be translated back
    to offsets into the original."""
    normalized_chars: list[str] = []
    index_map: list[int] = []
    prev_was_space = True  # drop leading whitespace too
    for i, ch in enumerate(text):
        if ch.isalnum():
            normalized_chars.append(ch.lower())
            index_map.append(i)
            prev_was_space = False
        elif (ch.isspace() or ch in _DASH_CHARS) and not prev_was_space:
            normalized_chars.append(" ")
            index_map.append(i)
            prev_was_space = True
        # else: other punctuation - dropped entirely
    while normalized_chars and normalized_chars[-1] == " ":
        normalized_chars.pop()
        index_map.pop()
    return "".join(normalized_chars), index_map


def _find_loose_span(
    needle: str, haystack_norm: str, haystack_map: list[int]
) -> tuple[int, int] | None:
    """Find `needle` in the original text behind (haystack_norm,
    haystack_map), ignoring punctuation, case and whitespace differences.
    Returns the matched span's (start, end) offsets (end exclusive) into the
    *original* text, or None if not found."""
    needle_norm, _ = _normalize_for_matching(needle)
    if not needle_norm:
        return None
    pos = haystack_norm.find(needle_norm)
    if pos == -1:
        return None
    start = haystack_map[pos]
    end = haystack_map[pos + len(needle_norm) - 1] + 1
    return start, end


# Matches markdown-style [anchor](url) links, as found in the model's
# response text.
MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")


def _linkify(text: str) -> str:
    """Render `text` as HTML, turning any markdown [anchor](url) links into
    real <a> links. Everything else is HTML-escaped as usual."""
    pieces = []
    cursor = 0
    for m in MARKDOWN_LINK_RE.finditer(text):
        pieces.append(html.escape(text[cursor : m.start()]))
        anchor, url = m.groups()
        pieces.append(f'<a href="{html.escape(url)}">{html.escape(anchor)}</a>')
        cursor = m.end()
    pieces.append(html.escape(text[cursor:]))
    return "".join(pieces)


def _mark_text(text: str, spans: list[tuple[int, str, str, str]]) -> str:
    """Render `text` as HTML, wrapping the substrings in `spans`
    (start, substring, colour, title) in <mark> tags. A span overlapping an
    earlier one (spans are applied in the order given, after sorting by
    start) is left unmarked. Markdown [anchor](url) links are rendered as
    real links throughout."""
    pieces = []
    cursor = 0
    for start, substring, color, title in sorted(spans, key=lambda span: span[0]):
        if start < cursor:
            continue
        pieces.append(_linkify(text[cursor:start]))
        pieces.append(
            f'<mark style="background-color:{color}" title="{html.escape(title)}">'
            f"{_linkify(substring)}</mark>"
        )
        cursor = start + len(substring)
    pieces.append(_linkify(text[cursor:]))
    return "".join(pieces)


def _assign_evidence_colors(
    response_norm: str, response_map: list[int], results: list[dict]
) -> list[str | None]:
    """Return a highlight colour for each item in `results`, or None if its
    evidence is a "no evidence" sentinel or none of its (ellipsis-split)
    fragments can be found in the response, loosely (ignoring punctuation,
    case and whitespace)."""
    colors = cycle(EVIDENCE_COLORS)
    assigned = []
    for item in results:
        evidence = item.get("evidence", "")
        parts = [] if _has_no_evidence(evidence) else _evidence_parts(evidence)
        found = any(
            _find_loose_span(part, response_norm, response_map) is not None
            for part in parts
        )
        assigned.append(next(colors) if found else None)
    return assigned


def _highlight_response(
    response: str,
    response_norm: str,
    response_map: list[int],
    results: list[dict],
    item_colors: list[str | None],
) -> str:
    """Render the response as HTML, wrapping each located evidence fragment
    in a <mark> using its item's assigned colour. A single evidence quote
    split on an ellipsis may match several, non-adjacent fragments; all are
    highlighted in the same colour. Matching ignores punctuation, case and
    whitespace, but the highlighted text is the original wording."""
    spans = []
    for item, color in zip(results, item_colors):
        if color is None:
            continue
        for part in _evidence_parts(item.get("evidence", "")):
            match = _find_loose_span(part, response_norm, response_map)
            if match is not None:
                start, end = match
                spans.append(
                    (
                        start,
                        response[start:end],
                        color,
                        f"Checklist {item['checklist']}",
                    )
                )
    return _mark_text(response, spans)


def _highlight_evidence(evidence: str, color: str) -> str:
    """Render an evidence quote as HTML, highlighting each of its
    (ellipsis-split) fragments in the given colour, leaving the ellipsis
    itself unhighlighted."""
    evidence_norm, evidence_map = _normalize_for_matching(evidence)
    spans = []
    for part in _evidence_parts(evidence):
        match = _find_loose_span(part, evidence_norm, evidence_map)
        if match is not None:
            start, end = match
            spans.append((start, evidence[start:end], color, ""))
    return _mark_text(evidence, spans)


def make_html_report(filename: str, judgement: dict) -> Path:
    """Write an HTML report to judgements/filename, with the raw response on
    the left and the checklist judgement on the right. Each located evidence
    quote is highlighted in the same colour in both columns, so you can see
    at a glance where an assessment's evidence came from. Evidence that
    wasn't found verbatim in the response is shown unhighlighted."""
    response = judgement["response"]
    results = judgement["results"]
    response_norm, response_map = _normalize_for_matching(response)
    item_colors = _assign_evidence_colors(response_norm, response_map, results)
    response_html = _highlight_response(
        response, response_norm, response_map, results, item_colors
    )

    items_html = []
    for item, color in zip(results, item_colors):
        evidence = item.get("evidence", "")
        if color:
            evidence_html = _highlight_evidence(evidence, color)
        else:
            evidence_html = f'<span class="not-found">{_linkify(evidence)}</span>'
        binary_mark = 1 if int(item["score"]) >= 5 else 0
        items_html.append(
            f"""
            <div class="item">
              <h3>{item["checklist"]}. {html.escape(item["checklist_text"])}</h3>
              <p><strong>Judge assessment:</strong> {html.escape(item["assessment"])}</p>
              <p><strong>Response extract:</strong> {evidence_html}</p>
              <div class="feedback" data-item="{item["checklist"]}">
                <span class="binary-mark">Judge score: {binary_mark} mark{"" if binary_mark == 1 else "s"}</span>
                <span class="score">({item["score"]}/10)</span>
                <span class="fb-label">Does response get this mark?</span>
                <button type="button" class="fb-btn fb-yes" data-value="yes">&#128077;</button>
                <button type="button" class="fb-btn fb-no" data-value="no">&#128078;</button>
              </div>
            </div>
            """
        )

    page = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>{html.escape(judgement["question"])}</title>
<style>
  body {{
    font-family: -apple-system, Helvetica, Arial, sans-serif;
    background: #ffffff;
    color: #1e1e1e;
    margin: 0;
    padding: 1.5rem;
  }}
  h1 {{ color: #FF51A9; }}
  h2 {{ color: #00FCE8; }}
  .meta {{ margin-bottom: 1rem; }}
  .columns {{
    display: flex;
    gap: 1.5rem;
    align-items: flex-start;
  }}
  .response, .judgement {{
    flex: 1 1 50%;
    min-width: 0;
    max-height: 85vh;
    overflow-y: auto;
    padding: 1rem;
    border: 1px solid #F0F0F0;
    border-radius: 6px;
  }}
  .response {{
    white-space: pre-wrap;
    line-height: 1.5;
  }}
  mark {{
    border-radius: 3px;
    padding: 0 2px;
  }}
  .item {{
    border-bottom: 1px solid #F0F0F0;
    padding-bottom: 0.75rem;
    margin-bottom: 0.75rem;
  }}
  .item h3 {{ margin-bottom: 0.25rem; }}
  .binary-mark {{ font-weight: bold; }}
  .score {{ color: #888; font-size: 0.9em; }}
  .not-found {{ font-style: italic; color: #888; }}
  .feedback {{
    margin-top: 0.5rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
  }}
  .fb-label {{ font-weight: bold;}}
  .fb-btn {{
    border: 1px solid #F0F0F0;
    background: #ffffff;
    color: #1e1e1e;
    border-radius: 4px;
    padding: 2px 4px;
    cursor: pointer;
    font-size: 0.9em;
  }}
  .fb-btn.active {{ background: #F0F0F0; border-color: #888; }}
  #save-feedback {{
    position: fixed;
    top: 1rem;
    right: 1.5rem;
    background: #00FCE8;
    border: none;
    border-radius: 4px;
    padding: 4px 12px;
    font-weight: bold;
    cursor: pointer;
    z-index: 10;
  }}
</style>
</head>
<body>
  <button type="button" id="save-feedback">Save feedback</button>
  <h1>{html.escape(judgement["question"])}</h1>
  <p class="meta"><strong>Model:</strong> {html.escape(judgement["model"])}
     &nbsp;&nbsp; <strong>Date:</strong> {html.escape(judgement["response_date"])}</p>
  <div class="columns">
    <div class="response"><h2>Response</h2>{response_html}</div>
    <div class="judgement"><h2>Judgement</h2>{"".join(items_html)}</div>
  </div>
  <script>
    (function () {{
      const storageKey = {
        json.dumps(f"judge-feedback:{judgement['model']}:{judgement['response_date']}")
    };
      const meta = {
        json.dumps(
            {
                "question": judgement["question"],
                "model": judgement["model"],
                "response_date": judgement["response_date"],
                "items": [
                    {
                        "checklist": item["checklist"],
                        "checklist_text": item["checklist_text"],
                        "score": item["score"],
                    }
                    for item in results
                ],
            }
        )
    };

      function loadState() {{
        try {{
          return JSON.parse(localStorage.getItem(storageKey)) || {{}};
        }} catch (e) {{
          return {{}};
        }}
      }}

      function saveState(state) {{
        localStorage.setItem(storageKey, JSON.stringify(state));
      }}

      const state = loadState();

      function applyButtonState(itemEl, value) {{
        itemEl.querySelectorAll(".fb-btn").forEach((btn) => {{
          btn.classList.toggle("active", btn.dataset.value === value);
        }});
      }}

      document.querySelectorAll(".feedback").forEach((itemEl) => {{
        const key = itemEl.dataset.item;
        applyButtonState(itemEl, state[key]);
        itemEl.querySelectorAll(".fb-btn").forEach((btn) => {{
          btn.addEventListener("click", () => {{
            const value = btn.dataset.value;
            state[key] = state[key] === value ? null : value;
            if (state[key] === null) {{
              delete state[key];
            }}
            saveState(state);
            applyButtonState(itemEl, state[key]);
          }});
        }});
      }});

      document.getElementById("save-feedback").addEventListener("click", () => {{
        const currentState = loadState();
        const payload = {{
          question: meta.question,
          model: meta.model,
          response_date: meta.response_date,
          results: meta.items.map((item) => ({{
            checklist: item.checklist,
            checklist_text: item.checklist_text,
            score: item.score,
            human_correct: currentState[String(item.checklist)] ?? null,
          }})),
        }};
        const blob = new Blob([JSON.stringify(payload, null, 2)], {{
          type: "application/json",
        }});
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `${{meta.model}}_${{meta.response_date}}_feedback.json`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
      }});
    }})();
  </script>
</body>
</html>
"""
    JUDGEMENTS_DIR.mkdir(exist_ok=True)
    report_path = JUDGEMENTS_DIR / filename
    report_path.write_text(page)
    return report_path


async def main() -> None:
    load_dotenv()
    models = ["gpt-6.1-sol", "gemini-4-argon", "grok-4.7", "claude-sonnet-5-5"]

    os.environ["BENCHMARK_DB"] = DEFAULT_DB_PATH
    question_service = PolygraphResponseService()

    for question, checklist in MARKING_SCHEMES.items():
        question_id = question_service.get_question_id(question)
        if question_id is None:
            raise ValueError(
                f"No question found matching {question!r} in {DEFAULT_DB_PATH}"
            )

        for model in models:
            for response_date in [
                date(2026, 12, 14),
                date(2026, 12, 15),
                date(2026, 12, 16),
            ]:
                response = get_response(
                    question, model, response_date, db_path=DEFAULT_DB_PATH
                )
                judge = Judge(question, response, checklist, response_date)
                result = await judge.judge_response()
                check_evidence(response, result)

                judgement = {
                    "question": question,
                    "model": model,
                    "response_date": response_date.isoformat(),
                    "response": response,
                    "results": result,
                }
                basename = f"q{question_id}_{model}_{response_date.isoformat()}"
                report_path = make_report(f"{basename}.md", judgement)
                print(f"Report written to {report_path}")
                html_report_path = make_html_report(f"{basename}.html", judgement)
                print(f"HTML report written to {html_report_path}")


if __name__ == "__main__":
    asyncio.run(main())
