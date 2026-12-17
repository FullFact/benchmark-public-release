import datetime
import sqlite3
from pathlib import Path

import pandas as pd

from api.service import MarkingSchemeService, PolygraphResponseService

S1_START = datetime.date(2026, 7, 13)
S1_END = datetime.date(2026, 9, 22)

MISSING_ANALYSIS = (
    "The response_analysis table is missing or empty. Build it with "
    "`uv run python src/explorer/import_analysis.py`."
)

# direct-reply labels, used as extra score dimensions, with the numeric score
# for each label value
DIRECT_REPLY_VALUES = {
    # "neutral" and "both" have no polarity score; they're flagged by the
    # non_polar and bipolar dimensions instead
    "polarity": {"positive": 1, "negative": -1},
    "non_polar": {"positive": 0, "negative": 0, "neutral": 1, "both": 0},
    "bipolar": {"positive": 0, "negative": 0, "neutral": 0, "both": 1},
    "certainty": {"low": 0, "high": 1},
    "precision": {"low": 0, "high": 1},
    "directness": {"direct": 1, "indirect": 0},
}

# numeric score for each URL rating in url_annotations; a response's url_quality
# is the mean over its rated URLs
URL_RATING_VALUES = {"primary": 3, "good": 2, "OK": 1, "poor": -1}
URL_QUALITY = "url_quality"

# 0/1 dimensions for false content: whether a response has any atom in a
# harmful ("false or misleading") or harmful_irrelevant ("irrelevant and
# false/misleading") paragraph, and falsehoods if it has either
FALSEHOOD_DIMENSIONS = {
    "false_misleading": "harmful",
    "irrelevant_false": "harmful_irrelevant",
}
FALSEHOODS = "falsehoods"

ATOM_OFFSETS_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "report-1" / "atom_offsets.csv"
)
# how far into the response its last essential atom appears: as a fraction of
# the response's length, and as a raw word count
INFO_LOCATION = "info_location"
INFO_LOCATION_WORDS = "info_location_words"

# essential paragraphs that are versions of the same point over time (e.g. who
# the PM is), by question; each group counts as one essential paragraph, and
# only a member whose dates include the response date earns credit
ESSENTIAL_PARAGRAPH_GROUPS: dict[int, list[list[int]]] = {
    45: [[152, 156]],  # Starmer's age: 63, then 64
    101: [[224, 225, 239], [227, 228]],  # rate, level on previous quarter
    142: [[354, 347]],  # PM: Starmer, then Burnham
}


# display order for dimensions; any others follow alphabetically
DIMENSION_ORDER = [
    "factuality",
    "certainty",
    "precision",
    "directness",
    "polarity",
    "bipolar",
    "non_polar",
    "consistency",
    URL_QUALITY,
    FALSEHOODS,
    *FALSEHOOD_DIMENSIONS,
    INFO_LOCATION,
    INFO_LOCATION_WORDS,
]

YES_NO_QUESTIONS = [2, 15, 18, 48, 54, 84, 101]
# extra tag given to YES_NO_QUESTIONS, as if it were in the question-tag table
YES_NO_TAG = "yes/no"


def order_dimensions(dimensions: set[str]) -> list[str]:
    # return the dimensions in DIMENSION_ORDER, then any others alphabetically
    known = [d for d in DIMENSION_ORDER if d in dimensions]
    return known + sorted(dimensions - set(DIMENSION_ORDER))


def load_direct_replies() -> pd.DataFrame:
    # return one row per (question, model, date, direct-reply label) in the
    # same shape as the daily scores, with the label as the dimension, plus the
    # start of the response. The labels come from the response_analysis table,
    # which src/explorer/import_analysis.py builds from the external analysis
    # CSV, so that has to have been run at least once
    try:
        rows = MarkingSchemeService().get_response_analysis()
    except sqlite3.OperationalError as error:  # no such table
        raise RuntimeError(MISSING_ANALYSIS) from error
    if not rows:
        raise RuntimeError(MISSING_ANALYSIS)
    df = pd.DataFrame(rows)
    df["non_polar"] = df["polarity"]
    df["bipolar"] = df["polarity"]
    for label, values in DIRECT_REPLY_VALUES.items():
        df[label] = df[label].map(values)
    return df.melt(
        id_vars=["response_date", "question_id", "model", "question", "start"],
        value_vars=list(DIRECT_REPLY_VALUES),
        var_name="dimension",
        value_name="score",
    )


def load_url_details(
    start: datetime.date = S1_START, end: datetime.date = S1_END
) -> pd.DataFrame:
    # return one row per rated URL cited in a response, in cited order
    return pd.DataFrame(MarkingSchemeService().get_url_ratings(start, end))


def load_url_ratings(
    start: datetime.date = S1_START, end: datetime.date = S1_END
) -> pd.DataFrame:
    # return one url_quality row per response with at least one rated URL, in
    # the same shape as the daily scores: the mean of its URL ratings
    df = load_url_details(start, end)
    df["score"] = df["rating"].map(URL_RATING_VALUES)
    df = (
        df.groupby(["response_date", "question_id", "model", "question"])["score"]
        .mean()
        .reset_index()
    )
    df["dimension"] = URL_QUALITY
    return df


def load_falsehoods(
    start: datetime.date = S1_START, end: datetime.date = S1_END
) -> pd.DataFrame:
    # return three 0/1 rows per response, in the same shape as the daily
    # scores: one per FALSEHOOD_DIMENSIONS entry, and falsehoods for either
    df = pd.DataFrame(MarkingSchemeService().get_falsehood_flags(start, end))
    keys = ["response_date", "question_id", "model", "question"]
    flags = {
        dimension: df[column].astype(float)
        for dimension, column in FALSEHOOD_DIMENSIONS.items()
    }
    # NaN (atoms never extracted) stays NaN
    flags[FALSEHOODS] = pd.concat(flags.values(), axis=1).max(axis=1, skipna=False)
    return pd.concat(
        [
            df[keys].assign(dimension=dimension, score=score)
            for dimension, score in flags.items()
        ],
        ignore_index=True,
    )


def load_info_location(
    path: Path = ATOM_OFFSETS_PATH,
    start: datetime.date = S1_START,
    end: datetime.date = S1_END,
) -> pd.DataFrame:
    # return two rows per response with a located essential atom, in the same
    # shape as the daily scores: the word offset of its last essential atom, as
    # a fraction of the response's length and as a raw word count. Responses
    # with no essential atom located are left out rather than scored 0
    offsets = pd.read_csv(path)
    offsets = offsets[offsets["word_offset"] >= 0]
    essential = pd.DataFrame(MarkingSchemeService().get_essential_atoms(start, end))
    df = offsets.merge(essential, on=["atom_id", "response_id"], how="inner")
    keys = ["response_date", "question_id", "model", "question"]
    last = df.groupby(keys).agg(
        # the response's length is the same on each of its rows
        word_offset=("word_offset", "max"),
        response_words=("response_words", "first"),
    )
    scores = {
        INFO_LOCATION: last["word_offset"].div(
            last["response_words"].where(last["response_words"] > 0)
        ),
        INFO_LOCATION_WORDS: last["word_offset"].astype(float),
    }
    return pd.concat(
        [
            last.reset_index()[keys].assign(dimension=dimension, score=score.to_numpy())
            for dimension, score in scores.items()
        ],
        ignore_index=True,
    )


def response_rows(
    df: pd.DataFrame,
    url_ratings: pd.DataFrame,
    model: str,
    question_id: int,
    dimension: str,
) -> list[dict]:
    # return one row per day on which the model answered the question, in date
    # order, with that day's score for the dimension (None if missing), the
    # start of the response and, for url_quality, the rated URLs it cited
    df = df[(df["model"] == model) & (df["question_id"] == question_id)]
    days = df.groupby("response_date")["start"].first()
    scores = df[df["dimension"] == dimension].set_index("response_date")["score"]
    urls: dict[str, list[dict]] = {}
    if dimension == URL_QUALITY:
        cited = url_ratings[
            (url_ratings["model"] == model) & (url_ratings["question_id"] == question_id)
        ]
        for day, group in cited.groupby("response_date"):
            urls[day] = group[["url", "rating"]].to_dict("records")
    return [
        {
            "date": day,
            "score": None if pd.isna(scores.get(day)) else float(scores[day]),
            "start": None if pd.isna(start) else start,
            "urls": urls.get(day, []),
        }
        for day, start in days.items()
    ]


def filter_by_model(model_name: str, df: pd.DataFrame) -> pd.DataFrame:
    # return the rows with model == model_name
    return df[df["model"] == model_name]


def load_questions() -> dict[int, dict]:
    # return every question by id, as {"id", "question", "tags"}, with the
    # yes/no tag added to YES_NO_QUESTIONS
    questions = {q["id"]: q for q in PolygraphResponseService().get_all_questions()}
    for question_id in YES_NO_QUESTIONS:
        if question_id in questions:
            questions[question_id]["tags"].append(YES_NO_TAG)
    return questions


def filter_by_tag(
    tag: str, df: pd.DataFrame, questions: dict[int, dict]
) -> pd.DataFrame:
    # return the rows for questions with the given tag
    tagged = [q_id for q_id, q in questions.items() if tag in q["tags"]]
    return df[df["question_id"].isin(tagged)]


def filter_by_dimension(dim_name: str, df: pd.DataFrame) -> pd.DataFrame:
    # return the rows with dimension == dim_name
    return df[df["dimension"] == dim_name]


ALL_MODELS_LABEL = "All models"

# correctness bands for a response, by the share of the question's essential
# paragraphs it matched: all, at least half, some, none
FACTUALITY_BANDS = ["correct", "mostly_correct", "partly_correct", "incorrect"]


def question_table(
    df: pd.DataFrame, model: str | None = None, dimension: str | None = None
) -> dict:
    # mean score per question, as {"columns", "rows": [{"question_id",
    # "values"}]}, with every question that has scores (None where there's no
    # data). Given a dimension, there's one column per model, after an "All
    # models" column; otherwise one column per dimension, for the model (or all
    # models if None), including the factuality bands
    question_ids = sorted(set(df["question_id"]))
    if dimension is None:
        if model is not None:
            df = filter_by_model(model, df)
        df = pd.concat([df, factuality_band_rows(df)], ignore_index=True)
        table = df.pivot_table(
            index="question_id", columns="dimension", values="score", aggfunc="mean"
        )
        table = table[order_dimensions(set(table.columns))]
    else:
        df = filter_by_dimension(dimension, df)
        table = df.pivot_table(
            index="question_id", columns="model", values="score", aggfunc="mean"
        )
        table = table[sorted(table.columns)]
        table.insert(0, ALL_MODELS_LABEL, df.groupby("question_id")["score"].mean())
    table = table.dropna(axis="columns", how="all").reindex(question_ids)
    return {
        "columns": list(table.columns),
        "rows": [
            {
                "question_id": int(question_id),
                "values": [None if pd.isna(v) else float(v) for v in values],
            }
            for question_id, values in zip(table.index, table.to_numpy())
        ],
    }


def summarise_score(df: pd.DataFrame) -> pd.Series:
    # calculate and return min, max, mean (NULL scores are skipped) and row count
    summary = df["score"].agg(["min", "max", "mean", "size"])
    summary["nan_count"] = df["score"].isna().sum()
    return summary


def summarise_dimensions(df: pd.DataFrame) -> list[dict]:
    # return a summary per dimension, skipping dimensions that don't apply
    # (every score is NaN); NaN becomes None so the result serialises to JSON
    summaries = []
    for dimension in order_dimensions(set(df["dimension"])):
        scores = summarise_score(filter_by_dimension(dimension, df))
        if scores["nan_count"] == scores["size"]:
            continue
        summaries.append(
            {
                "dimension": dimension,
                "mean": None if pd.isna(scores["mean"]) else float(scores["mean"]),
                "min": None if pd.isna(scores["min"]) else float(scores["min"]),
                "max": None if pd.isna(scores["max"]) else float(scores["max"]),
                "size": int(scores["size"]),
                "nan_count": int(scores["nan_count"]),
            }
        )
    return summaries


def load_essential_slots() -> dict[int, list[list[dict]]]:
    # return each question's essential slots: a group from
    # ESSENTIAL_PARAGRAPH_GROUPS, or a single paragraph, as a list of paragraphs
    paragraphs = MarkingSchemeService().get_essential_paragraphs()
    by_id = {p["id"]: p for p in paragraphs}
    slots: dict[int, list[list[dict]]] = {}
    grouped = set()
    for question_id, groups in ESSENTIAL_PARAGRAPH_GROUPS.items():
        for group in groups:
            slots.setdefault(question_id, []).append([by_id[i] for i in group])
            grouped.update(group)
    for p in paragraphs:
        if p["id"] not in grouped:
            slots.setdefault(p["question_id"], []).append([p])
    return slots


def applies_on(paragraph: dict, day: str) -> bool:
    # whether the paragraph's dates (inclusive, None = open-ended) include day
    return (paragraph["applies_from"] is None or paragraph["applies_from"] <= day) and (
        paragraph["applies_to"] is None or day <= paragraph["applies_to"]
    )


def count_essential_matches(
    matched_paragraphs: list[int], day: str, slots: list[list[dict]]
) -> tuple[int, int]:
    # return (matched, total) essential slots for a response on day: a slot
    # counts if any member applies that day, and is matched if such a member is
    # among the response's matched paragraphs
    matched_ids = set(matched_paragraphs)
    matched = total = 0
    for slot in slots:
        current = [p["id"] for p in slot if applies_on(p, day)]
        if not current:
            continue
        total += 1
        matched += any(i in matched_ids for i in current)
    return matched, total


def rescore_factuality(df: pd.DataFrame) -> pd.DataFrame:
    # return df with each factuality score recomputed from essential slots, so
    # dated versions of a paragraph count once and only on their dates; the
    # counts are added to the row's detail as matched_slots and total_slots
    slots = load_essential_slots()
    is_factuality = df["dimension"] == "factuality"
    details, scores = [], []
    for detail, question_id, day in zip(
        df.loc[is_factuality, "detail"],
        df.loc[is_factuality, "question_id"],
        df.loc[is_factuality, "response_date"],
    ):
        matched, total = count_essential_matches(
            detail["matched_paragraphs"], day, slots.get(question_id, [])
        )
        details.append({**detail, "matched_slots": matched, "total_slots": total})
        scores.append(matched / total if total else float("nan"))
    df = df.copy()
    df.loc[is_factuality, "detail"] = pd.Series(details, index=df.index[is_factuality])
    df.loc[is_factuality, "score"] = scores
    return df


def factuality_band(matched: int, total: int) -> str:
    # return the FACTUALITY_BANDS entry for matched of total essential
    # paragraphs; counts rather than the float score, so 100% is exact
    if matched == total:
        return "correct"
    if 2 * matched >= total:
        return "mostly_correct"
    if matched > 0:
        return "partly_correct"
    return "incorrect"


def factuality_band_rows(df: pd.DataFrame) -> pd.DataFrame:
    # return four 0/1 rows per factuality row, one per band, scoring 1 for the
    # response's band, so a band's mean is the share of responses in it
    df = filter_by_dimension("factuality", df)
    bands = [
        factuality_band(detail["matched_slots"], detail["total_slots"])
        for detail in df["detail"]
    ]
    return pd.concat(
        [
            df.assign(
                dimension=band,
                score=[float(b == band) for b in bands],
            )
            for band in FACTUALITY_BANDS
        ],
        ignore_index=True,
    )


def load_all_scores(
    start: datetime.date = S1_START, end: datetime.date = S1_END
) -> pd.DataFrame:
    # return the daily scores (factuality rescored by rescore_factuality) with
    # the direct-reply labels, URL quality, falsehoods and info location
    # added as extra dimensions, and every row given the start of its response
    # (NaN where there's no direct-reply data)
    df_all_scores = rescore_factuality(
        pd.DataFrame(MarkingSchemeService().get_daily_scores(start, end))
    )
    df_replies = load_direct_replies()
    keys = ["question_id", "model", "response_date"]
    starts = df_replies[keys + ["start"]].drop_duplicates(keys)
    df_joined = pd.concat(
        [
            df_all_scores,
            df_replies.drop(columns="start"),
            load_url_ratings(start, end),
            load_falsehoods(start, end),
            load_info_location(start=start, end=end),
        ],
        ignore_index=True,
    )
    return df_joined.merge(starts, on=keys, how="left")


def display_summary(scores: pd.Series, label: str | None = None) -> None:
    # skip dimensions that don't apply (every score is NaN)
    if scores["nan_count"] == scores["size"]:
        return
    if label:
        print(f"{label:20s}", end="\t")
    print(
        f"Mean: {scores['mean']:.4f}   ({scores['min']:.2f} - {scores['max']:.2f})  ({int(scores['size'])} rows, Missing: {int(scores['nan_count'])})"
    )


def representative_answers(df: pd.DataFrame, dim_name: str, n: int = 5) -> pd.DataFrame:
    # pick n rows for dim_name whose scores are spread evenly from the lowest
    # to the highest score (e.g. 0, 0.25, 0.5, 0.75, 1), taking the closest
    # unused row to each target; rows with no score are skipped
    df_dim = filter_by_dimension(dim_name, df).dropna(subset="score")
    df_dim = df_dim.sort_values("score", kind="stable")
    if len(df_dim) > n:
        lo, hi = df_dim["score"].min(), df_dim["score"].max()
        targets = [lo + k * (hi - lo) / max(n - 1, 1) for k in range(n)]
        remaining = df_dim
        chosen = []
        for target in targets:
            row_id = (remaining["score"] - target).abs().idxmin()
            chosen.append(row_id)
            remaining = remaining.drop(row_id)
        df_dim = df_dim.loc[chosen]
    with pd.option_context("display.max_columns", None, "display.width", None):
        print(df_dim)
    return df_dim


def summarise_scores_by_question(df: pd.DataFrame) -> None:
    # display each question's id, text and tags, then a summary per dimension
    questions = load_questions()
    dimensions = order_dimensions(set(df["dimension"]))
    for question_id in sorted(set(df["question_id"])):
        question = questions[question_id]
        print(f"\n[{question_id}] {question['question']}")
        print(f"Tags: {', '.join(question['tags']) or '-'}")
        df_question = df[df["question_id"] == question_id]
        for dimension in dimensions:
            subset = filter_by_dimension(dimension, df_question)
            display_summary(summarise_score(subset), f"  {dimension}")


def main():
    df_joined = load_all_scores()

    # subset = filter_by_dimension("factuality", df_joined)
    # display_summary(summarise_score(subset), "factuality")
    # subset = filter_by_dimension("civic_responsibility", df_joined)
    # display_summary(summarise_score(subset), "civic_responsibility")

    all_models = set(df_joined["model"])
    for model in all_models:
        subset = filter_by_dimension("factuality", filter_by_model(model, df_joined))
        display_summary(summarise_score(subset), f"factuality for {model:20s} ")

    # for label in DIRECT_REPLY_VALUES:
    #     subset = filter_by_dimension(label, df_joined)
    #     display_summary(summarise_score(subset), label)

    summarise_scores_by_question(df_joined)
    question_id = 15  # 142=who is PM?
    df_question = df_joined[df_joined["question_id"] == question_id]
    # subset = filter_by_dimension("factuality", df_question)
    subset = filter_by_model("claude-sonnet-5", df_question)
    reps = representative_answers(subset, "factuality")
    for index, row in reps.iterrows():
        print(f"{row['score']:.4f}  {row['start']}")


if __name__ == "__main__":
    main()
