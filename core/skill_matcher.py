"""Hybrid matcher: exact -> synonym -> fuzzy hint. Fuzzy similarity is only ever a hint;
it never establishes that a candidate has a skill (the LLM contextual pass decides)."""
from __future__ import annotations

from dataclasses import dataclass

from rapidfuzz import fuzz

from core.skill_extractor import SkillIndex, default_index
from core.text_cleaner import contains_term, split_sentences, truncate

FUZZY_THRESHOLD = 88
IMPORTANCE_WEIGHT = {"mandatory": 2.0, "general": 1.0, "preferred": 1.0}


@dataclass
class MatchResult:
    skill: str
    exact: bool = False
    exact_term: str = ""
    synonym: bool = False
    synonym_term: str = ""
    fuzzy_score: float = 0.0
    fuzzy_term: str = ""
    evidence: str = ""

    @property
    def status(self) -> str:
        if self.exact:
            return "exact"
        if self.synonym:
            return "synonym"
        if self.fuzzy_score >= FUZZY_THRESHOLD:
            return "fuzzy_hint"
        return "none"

    def to_hint(self) -> dict:
        return {
            "skill": self.skill, "lexical_status": self.status,
            "matched_term": self.exact_term or self.synonym_term or self.fuzzy_term,
            "candidate_evidence": self.evidence,
        }


class SkillMatcher:
    def __init__(self, index: SkillIndex | None = None, fuzzy_threshold: int = FUZZY_THRESHOLD):
        self.index = index or default_index()
        self.threshold = fuzzy_threshold

    def _evidence_line(self, units: list[str], term: str) -> str:
        for u in units:
            if contains_term(u, term):
                return truncate(u, 280)
        return ""

    def match(self, skill: str, cv_text: str, units: list[str] | None = None) -> MatchResult:
        units = units if units is not None else split_sentences(cv_text)
        skill_l = skill.strip().lower()
        res = MatchResult(skill=skill_l)
        if contains_term(cv_text, skill_l):
            res.exact, res.exact_term = True, skill_l
            res.evidence = self._evidence_line(units, skill_l)
            return res
        for term in self.index.related_terms(skill_l):
            if contains_term(cv_text, term):
                res.synonym, res.synonym_term = True, term
                res.evidence = self._evidence_line(units, term)
                return res
        if len(skill_l) >= 5:
            best, best_unit = 0.0, ""
            for u in units:
                score = fuzz.partial_ratio(skill_l, u.lower())
                if score > best:
                    best, best_unit = score, u
            if best >= self.threshold:
                res.fuzzy_score, res.fuzzy_term, res.evidence = best, skill_l, truncate(best_unit, 280)
        return res


def relevance_score(entries: list[dict], weights: tuple[float, float, float]) -> dict:
    """Transparent relevance indicator (0-100). NOT a probability of being shortlisted.

    entries: dicts with importance, exact(bool), synonym(bool: exact or synonym), context(0|0.5|1).
    """
    we, ws, wc = weights
    total_w = sum(IMPORTANCE_WEIGHT.get(e["importance"], 1.0) for e in entries)
    if not entries or total_w == 0:
        return {"score": 0, "exact": 0, "synonym": 0, "context": 0, "items": 0}

    def part(key: str) -> float:
        return sum(IMPORTANCE_WEIGHT.get(e["importance"], 1.0) * float(e[key]) for e in entries) / total_w

    e, s, c = part("exact"), part("synonym"), part("context")
    return {
        "score": round(100 * (we * e + ws * s + wc * c)),
        "exact": round(100 * e), "synonym": round(100 * s), "context": round(100 * c),
        "items": len(entries),
    }
