"""Text preprocessing and label definitions.

Preprocessing is deliberately light: for sentiment, words such as "not" and
punctuation such as "!" carry meaning and must NOT be removed (Lect 22-23, sec. 8).
"""

import html
import re

import pandas as pd

LABEL_NAMES = {0: "negative", 1: "neutral", 2: "positive"}

_BR_TAG = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
_HTML_TAG = re.compile(r"<[^>]+>")
_WHITESPACE = re.compile(r"\s+")


def rating_to_label(star_rating: int) -> int:
    """Map a 1-5 star rating to a sentiment label: 1-2 -> 0, 3 -> 1, 4-5 -> 2."""
    if star_rating not in (1, 2, 3, 4, 5):
        raise ValueError(f"Invalid star rating: {star_rating!r}")
    if star_rating <= 2:
        return 0
    if star_rating == 3:
        return 1
    return 2


def clean_text(text: object) -> str:
    """Light cleaning: unescape HTML entities, drop HTML tags, collapse whitespace.

    Lower-casing is left to the vectorizer. Negations and punctuation are kept.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = html.unescape(str(text))
    text = _BR_TAG.sub(" ", text)
    text = _HTML_TAG.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


def build_text(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Combine the text columns (e.g. headline + body) into one cleaned string per review."""
    parts = [df[c].map(clean_text) for c in columns]
    combined = parts[0]
    for p in parts[1:]:
        combined = combined.str.cat(p, sep=" . ")
    return combined.str.strip(" .")
