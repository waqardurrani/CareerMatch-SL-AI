"""Shared text utilities: normalisation, safe term matching, line/sentence splitting."""
from __future__ import annotations

import re
from functools import lru_cache

# Short or very common words that would create false positives if matched case-insensitively.
_CAPITALISED_ONLY = {"excel", "outlook", "word", "powerpoint"}


def normalise(text: str) -> str:
    text = (text or "").replace("\u2019", "'").replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u2022", "-").replace("\u25cf", "-").replace("\u25aa", "-").replace("\u2023", "-")
    return re.sub(r"[ \t]+", " ", text)


@lru_cache(maxsize=4096)
def _pattern(term: str, flags: int) -> re.Pattern:
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?:s|es)?(?![A-Za-z0-9])", flags)


def contains_term(text: str, term: str) -> bool:
    """Whole-word, case-insensitive containment. Short or ambiguous terms (e.g. 'SAT', 'AP',
    'Excel') must appear in upper/capitalised form to avoid matching ordinary words."""
    term = term.strip()
    if not term:
        return False
    low = term.lower()
    if len(term) <= 3 and low.isalpha():
        return bool(_pattern(term.upper(), 0).search(text))
    if low in _CAPITALISED_ONLY:
        return bool(_pattern(term.capitalize(), 0).search(text)) or bool(_pattern(term.upper(), 0).search(text))
    return bool(_pattern(term, re.IGNORECASE).search(text))


def split_lines(text: str) -> list[str]:
    out = []
    for raw in normalise(text).split("\n"):
        line = raw.strip(" \t-*>\u2022")
        if line:
            out.append(line)
    return out


def split_sentences(text: str) -> list[str]:
    """Return evidence-sized units: bullet lines, and sentences within long lines."""
    units: list[str] = []
    for line in split_lines(text):
        if len(line) > 220:
            units.extend(s.strip() for s in re.split(r"(?<=[.!?;])\s+", line) if s.strip())
        else:
            units.append(line)
    return units


def truncate(text: str, limit: int = 300) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "\u2026"
