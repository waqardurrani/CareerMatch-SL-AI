"""Heuristic CV / profile parsing (no LLM): contact details, name and sections."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from core.text_cleaner import normalise, split_lines, split_sentences

_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_PHONE = re.compile(r"(?<!\d)(\+?\d[\d\s().\-]{7,17}\d)(?!\d)")
_LINKEDIN = re.compile(r"(?:https?://)?(?:[a-z]{2,3}\.)?linkedin\.com/in/[A-Za-z0-9\-_%]+/?", re.I)
_SECTION_HEADERS = {
    "summary": r"(professional )?(summary|profile|objective|about( me)?)",
    "experience": r"(work |professional |employment )?(experience|history)|career history",
    "education": r"education|academic|qualifications",
    "skills": r"(key |core |technical )?skills|competenc(y|ies)|expertise",
    "projects": r"projects?",
    "certifications": r"certifications?|licen[cs]es?|training|courses",
    "achievements": r"achievements?|awards?|accomplishments?",
}
_HEADING_WORDS = re.compile(
    r"^(curriculum vitae|cv|resume|r\u00e9sum\u00e9|profile|summary|experience|education|skills|contact|"
    r"professional|work|employment|about)", re.I)


@dataclass
class ParsedCV:
    name: str | None
    email: str | None
    phone: str | None
    linkedin: str | None
    sections: dict[str, list[str]] = field(default_factory=dict)
    lines: list[str] = field(default_factory=list)
    units: list[str] = field(default_factory=list)


def extract_email(text: str) -> str | None:
    m = _EMAIL.search(text)
    return m.group(0) if m else None


def extract_phone(text: str) -> str | None:
    for m in _PHONE.finditer(text):
        digits = re.sub(r"\D", "", m.group(1))
        if 9 <= len(digits) <= 15 and not re.fullmatch(r"(19|20)\d{2}\D*(19|20)\d{2}", m.group(1).strip()):
            return m.group(1).strip()
    return None


def extract_name(text: str) -> str | None:
    lines = split_lines(text)
    for line in lines[:8]:
        m = re.match(r"^\s*(?:full\s+)?name\s*[:\-]\s*(.{3,60})$", line, re.I)
        if m:
            return m.group(1).strip()
    for line in lines[:6]:
        if _EMAIL.search(line) or any(ch.isdigit() for ch in line) or _HEADING_WORDS.match(line):
            continue
        words = re.sub(r"[,|].*$", "", line).split()
        if 2 <= len(words) <= 4 and all(re.fullmatch(r"[A-Z][A-Za-z'.\-]+|[a-z]{1,3}", w) for w in words):
            if words[0][0].isupper():
                return " ".join(words)
    return None


def parse_sections(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {k: [] for k in _SECTION_HEADERS}
    sections["other"] = []
    current = "other"
    for line in split_lines(normalise(text)):
        bare = re.sub(r"[^A-Za-z &/]", "", line).strip().lower()
        if bare and len(line) < 50:
            hit = next((k for k, p in _SECTION_HEADERS.items() if re.fullmatch(p, bare)), None)
            if hit:
                current = hit
                continue
        sections[current].append(line)
    return sections


def parse_cv(text: str) -> ParsedCV:
    li = _LINKEDIN.search(text)
    return ParsedCV(
        name=extract_name(text),
        email=extract_email(text),
        phone=extract_phone(text),
        linkedin=li.group(0) if li else None,
        sections=parse_sections(text),
        lines=split_lines(text),
        units=split_sentences(text),
    )
