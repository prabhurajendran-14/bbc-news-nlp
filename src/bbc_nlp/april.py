"""Extract what happened, or was scheduled to happen, in April.

The first version of this project (2025) kept every article containing the string "april" and ran
an abstractive summariser over the first 1,024 characters. That summary often
described the article's main story rather than the April event, and the
substring test also caught "April" as a first name. Here the April sentences
themselves are pulled out, so each row is a dated event with its context, and
each is tagged as past or upcoming from its wording.
"""

from __future__ import annotations

import re

import pandas as pd

# "April", "Apr", with an optional day before or after and an optional year.
APRIL = re.compile(
    r"\b(?:(?P<day1>\d{1,2})(?:st|nd|rd|th)?\s+)?(?:April\b|Apr\b\.?)"
    r"(?!\s+(?-i:[A-Z])[a-z]+\b(?!\s+\d))"  # skip names such as "April Ashley"
    r"(?:\s+(?P<day2>\d{1,2})(?:st|nd|rd|th)?\b)?(?:,?\s+(?P<year>(?:19|20)\d{2}))?",
)
FUTURE = re.compile(
    r"\b(will|would|shall|due|scheduled|set to|expected|plans?|planned|"
    r"intends?|is to|are to|next|upcoming|aims? to|aiming|hopes? to|hoping|"
    r"preparing|targeting|looking to|expects?|coming|ahead of|in time for|from april)\b",
    re.I,
)
_SENTENCE = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"'”’)]))\s+(?=[\"'“‘(A-Z0-9])|\n+")


# The articles date from 2004-05, so an April in an earlier year is history.
CORPUS_YEAR = 2005


def _timing(sentence: str, year: str | None) -> str:
    if year and int(year) < CORPUS_YEAR - 1:
        return "past/ongoing"
    if re.search(r"\b(since|last)\s+(?:\d{1,2}\s+)?April", sentence, re.I):
        return "past/ongoing"
    return "upcoming/scheduled" if FUTURE.search(sentence) else "past/ongoing"


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text) if s and s.strip()]


def april_events(docs: pd.DataFrame) -> pd.DataFrame:
    """Return one row per sentence that mentions a date in April.

    ``docs`` needs ``doc_id``, ``category``, ``title`` and ``text``; a
    ``subcategory`` column is carried through when present.
    """
    rows = []
    for doc in docs.itertuples(index=False):
        sentences = split_sentences(doc.text)
        for i, sentence in enumerate(sentences):
            if i == 0 and sentence == doc.title:
                continue  # headline, repeated in the body
            match = APRIL.search(sentence)
            if not match:
                continue
            day = match.group("day1") or match.group("day2")
            rows.append(
                {
                    "doc_id": doc.doc_id,
                    "category": doc.category,
                    "subcategory": getattr(doc, "subcategory", None),
                    "title": doc.title,
                    "date_mention": match.group(0).strip(),
                    "day": int(day) if day else None,
                    "year": int(match.group("year")) if match.group("year") else None,
                    "timing": _timing(sentence, match.group("year")),
                    "event": sentence,
                }
            )
    events = pd.DataFrame(
        rows,
        columns=[
            "doc_id",
            "category",
            "subcategory",
            "title",
            "date_mention",
            "day",
            "year",
            "timing",
            "event",
        ],
    )
    return events.astype({"day": "Int64", "year": "Int64"})


def summarise_by_article(events: pd.DataFrame) -> pd.DataFrame:
    """Collapse sentence-level events into one extractive summary per article."""
    return (
        events.groupby(["doc_id", "category", "subcategory", "title"], dropna=False)
        .agg(
            n_april_mentions=("event", "size"),
            timing=("timing", lambda s: "mixed" if s.nunique() > 1 else s.iloc[0]),
            april_summary=("event", " ".join),
        )
        .reset_index()
    )
