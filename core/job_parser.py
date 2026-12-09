"""Heuristic job-advertisement parsing (no LLM): title, requirement sections."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from core.text_cleaner import normalise, split_lines

_TITLE_WORDS = (
    "engineer", "manager", "officer", "analyst", "developer", "specialist", "coordinator", "accountant",
    "administrator", "director", "assistant", "executive", "supervisor", "consultant", "technician",
    "designer", "architect", "lead", "head", "controller", "planner", "buyer", "secretary", "associate",
    "intern", "trainee", "scientist", "programmer", "auditor", "surveyor", "inspector", "recruiter",
    "representative", "advisor", "adviser", "clerk", "superintendent", "foreman", "operator",
)
_TITLE_LABEL = re.compile(
    r"^\s*(?:job\s*title|position(?:\s*title)?|role|vacancy|title|job\s*role|post)\s*[:\-\u2013]\s*(.{3,100})$",
    re.IGNORECASE,
)
_HIRING_PHRASE = re.compile(
    r"(?:we(?:'re| are) (?:hiring|looking for|seeking|recruiting)|is (?:hiring|seeking|looking for)|"
    r"seeking|hiring)\s+(?:an?\s+|the\s+)?(?:experienced\s+|talented\s+|motivated\s+)?([A-Z][A-Za-z0-9&/,\-\. ]{3,70}?)(?:\s+(?:to|who|with|for|in|at|join)\b|[.,:;!]|$)"
)
_NOT_TITLE_START = re.compile(
    r"^(about|job description|description|overview|summary|requirements|responsibilities|apply|location|"
    r"salary|company|we |our |the company|posted|closing|deadline|qualifications|benefits|join)",
    re.IGNORECASE,
)

_SECTION_PATTERNS = {
    "requirements": r"(requirements?|qualifications?|what you(?:'ll)? need|what we(?:'re| are) looking for|"
                    r"essential|must have|minimum requirements?|skills? (?:and|&) (?:experience|qualifications)|"
                    r"who you are|candidate profile|about you)",
    "preferred": r"(preferred|desirable|nice to have|bonus|advantageous|good to have|plus points?|desired)",
    "responsibilities": r"(responsibilit(?:y|ies)|duties|what you(?:'ll| will) do|key tasks|role overview|"
                        r"the role|your role|accountabilities|day[- ]to[- ]day)",
}
_HEADER_LINE = re.compile(r"^[\s#*_\-]*([A-Za-z][A-Za-z '&/()\-]{2,60}?)[\s*_]*:?\s*$")

MANDATORY_CUES = re.compile(r"\b(must|required|essential|mandatory|minimum|need to have|should have)\b", re.I)
PREFERRED_CUES = re.compile(r"\b(preferred|desirable|nice to have|advantage|advantageous|bonus|plus|desired)\b", re.I)


@dataclass
class ParsedJob:
    title: str | None
    title_source: str  # "label" | "heading" | "phrase" | "none"
    sections: dict[str, list[str]] = field(default_factory=dict)
    lines: list[str] = field(default_factory=list)


def _looks_like_title(line: str) -> bool:
    if not (3 <= len(line) <= 90) or line.endswith((".", "?")):
        return False
    if _NOT_TITLE_START.match(line):
        return False
    low = line.lower()
    return any(re.search(rf"\b{w}s?\b", low) for w in _TITLE_WORDS)


def extract_job_title(text: str) -> tuple[str | None, str]:
    """Return (title, source). Source is 'none' when extraction fails."""
    lines = split_lines(text)
    for line in lines[:40]:
        m = _TITLE_LABEL.match(line)
        if m:
            return _clean_title(m.group(1)), "label"
    for line in lines[:6]:
        if _looks_like_title(line):
            return _clean_title(line), "heading"
    head = " ".join(lines[:15])
    m = _HIRING_PHRASE.search(head)
    if m and any(w in m.group(1).lower() for w in _TITLE_WORDS):
        return _clean_title(m.group(1)), "phrase"
    return None, "none"


def _clean_title(title: str) -> str:
    title = re.sub(r"\s*[\(\[].*?[\)\]]\s*", " ", title)           # drop "(Remote)" etc.
    title = re.split(r"\s+(?:-|\u2013|\||@|at)\s+", title)[0]        # drop "- Company"
    return " ".join(title.replace("*", "").replace("#", "").split()).strip(" -:,")


def parse_sections(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {"requirements": [], "preferred": [], "responsibilities": [], "other": []}
    current = "other"
    for line in split_lines(normalise(text)):
        header = _HEADER_LINE.match(line)
        if header and len(line) < 70:
            name = header.group(1).lower()
            matched = None
            for key, pat in _SECTION_PATTERNS.items():
                if re.search(pat, name):
                    matched = key
                    break
            if matched:
                current = matched
                continue
            if line.isupper() or line.endswith(":"):
                current = "other"
                continue
        sections[current].append(line)
    return sections


def parse_job(text: str) -> ParsedJob:
    title, source = extract_job_title(text)
    return ParsedJob(title=title, title_source=source, sections=parse_sections(text), lines=split_lines(text))
