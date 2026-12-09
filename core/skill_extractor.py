"""Skill dictionary loading and dictionary-based skill extraction from job text."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from config import DATA_DIR
from core.job_parser import MANDATORY_CUES, PREFERRED_CUES, parse_sections
from core.text_cleaner import contains_term, split_lines


@dataclass(frozen=True)
class SkillEntry:
    canonical: str
    category: str
    synonyms: tuple[str, ...]

    @property
    def terms(self) -> tuple[str, ...]:
        return (self.canonical, *self.synonyms)


class SkillIndex:
    """Lookup structure built from the JSON dictionary (extend the JSON, not the code)."""

    def __init__(self, entries: list[SkillEntry]):
        self.entries = entries
        self._by_term: dict[str, SkillEntry] = {}
        for e in entries:
            for t in e.terms:
                self._by_term.setdefault(t.lower(), e)

    @classmethod
    def from_file(cls, path: Path | str | None = None) -> "SkillIndex":
        path = Path(path) if path else DATA_DIR / "skill_synonyms.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        entries = []
        for category, skills in raw.get("categories", {}).items():
            for canonical, syns in skills.items():
                entries.append(SkillEntry(canonical.lower(), category, tuple(s.lower() for s in syns)))
        return cls(entries)

    def lookup(self, term: str) -> SkillEntry | None:
        return self._by_term.get(term.strip().lower())

    def related_terms(self, term: str) -> list[str]:
        entry = self.lookup(term)
        if not entry:
            return []
        return [t for t in entry.terms if t != term.strip().lower()]


@lru_cache(maxsize=1)
def default_index() -> SkillIndex:
    return SkillIndex.from_file()


@dataclass
class JobSkill:
    skill: str
    category: str
    importance: str  # "mandatory" | "preferred" | "general"
    mention: str     # the job-text line in which the skill appeared


def extract_job_skills(job_text: str, index: SkillIndex | None = None, limit: int = 40) -> list[JobSkill]:
    """Find dictionary skills (canonical or synonym) mentioned in the advertisement."""
    index = index or default_index()
    sections = parse_sections(job_text)
    section_of: dict[str, str] = {}
    for name, lines in sections.items():
        for ln in lines:
            section_of[ln] = name
    found: list[JobSkill] = []
    lines = split_lines(job_text)
    for entry in index.entries:
        best: JobSkill | None = None
        for ln in lines:
            if not any(contains_term(ln, t) for t in entry.terms):
                continue
            sec = section_of.get(ln, "other")
            if PREFERRED_CUES.search(ln) or sec == "preferred":
                imp = "preferred"
            elif MANDATORY_CUES.search(ln) or sec == "requirements":
                imp = "mandatory"
            else:
                imp = "general"
            rank = {"mandatory": 3, "general": 2, "preferred": 1}
            if best is None or rank[imp] > rank[best.importance]:
                best = JobSkill(entry.canonical, entry.category, imp, ln)
        if best:
            found.append(best)
    rank = {"mandatory": 0, "general": 1, "preferred": 2}
    found.sort(key=lambda s: rank[s.importance])
    return found[:limit]
