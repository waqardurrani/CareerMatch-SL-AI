"""Pydantic schemas for model output, JSON extraction and factual guardrails."""
from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from rapidfuzz import fuzz

from core.text_cleaner import contains_term, split_sentences


class InvalidAIResponse(Exception):
    """Model output could not be parsed or validated. `summary` contains field paths only (no user text)."""
    def __init__(self, summary: str):
        super().__init__(summary)
        self.summary = summary


def _s(v):
    return "" if v is None else str(v).strip()


def _list_str(v):
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    return [_s(x) for x in v if _s(x)][:40]


class _Base(BaseModel):
    model_config = ConfigDict(extra="ignore")


class SkillAssessment(_Base):
    skill: str
    importance: Literal["mandatory", "preferred", "responsibility"] = "mandatory"
    evidence_level: Literal["direct", "indirect", "none"] = "none"
    cv_evidence: str = ""
    job_context: str = ""

    @field_validator("skill", "cv_evidence", "job_context", mode="before")
    @classmethod
    def _t(cls, v):
        return _s(v)

    @field_validator("importance", "evidence_level", mode="before")
    @classmethod
    def _enum(cls, v):
        v = _s(v).lower()
        return {"required": "mandatory", "essential": "mandatory", "desirable": "preferred",
                "responsibilities": "responsibility", "partial": "indirect", "related": "indirect",
                "explicit": "direct", "missing": "none", "no": "none", "gap": "none"}.get(v, v)


class AnalysisResult(_Base):
    job_title: str = ""
    employer: str = ""
    mandatory_requirements: list[str] = Field(default_factory=list)
    preferred_requirements: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    candidate_name: str = ""
    candidate_summary: str = ""
    achievements: list[str] = Field(default_factory=list)
    skill_assessments: list[SkillAssessment]

    @field_validator("job_title", "employer", "candidate_name", "candidate_summary", mode="before")
    @classmethod
    def _t(cls, v):
        return _s(v)

    @field_validator("mandatory_requirements", "preferred_requirements", "responsibilities", "achievements", mode="before")
    @classmethod
    def _l(cls, v):
        return _list_str(v)

    @field_validator("skill_assessments")
    @classmethod
    def _nonempty(cls, v):
        if not v:
            raise ValueError("skill_assessments must not be empty")
        return v[:40]


Classification = Literal["matched", "underrepresented", "gap", "recommended_keyword", "improvement"]


class Recommendation(_Base):
    keyword: str
    priority: Literal["High", "Medium", "Low"] = "Medium"
    classification: Classification
    evidence: str = ""
    reason: str = ""
    cv_section: str = ""
    suggested_wording: str = ""

    @field_validator("keyword", "evidence", "reason", "cv_section", "suggested_wording", mode="before")
    @classmethod
    def _t(cls, v):
        return _s(v)

    @field_validator("priority", mode="before")
    @classmethod
    def _p(cls, v):
        v = _s(v).capitalize()
        return v if v in {"High", "Medium", "Low"} else "Medium"

    @field_validator("classification", mode="before")
    @classmethod
    def _c(cls, v):
        v = _s(v).lower().replace(" ", "_").replace("-", "_")
        return {"matched_skill": "matched", "match": "matched", "potential_gap": "gap", "skill_gap": "gap",
                "gaps": "gap", "keyword": "recommended_keyword", "recommended_keywords": "recommended_keyword",
                "under_represented": "underrepresented", "improvements": "improvement",
                "suggested_improvement": "improvement"}.get(v, v)


class CoverLetterContent(_Base):
    subject_line: str = ""
    paragraphs: list[str]

    @field_validator("subject_line", mode="before")
    @classmethod
    def _t(cls, v):
        return _s(v)

    @field_validator("paragraphs", mode="before")
    @classmethod
    def _p(cls, v):
        if isinstance(v, str):
            v = [p for p in re.split(r"\n\s*\n", v) if p.strip()]
        return [_s(x) for x in (v or []) if _s(x)]


class GenerationResult(_Base):
    recommendations: list[Recommendation] = Field(default_factory=list)
    cover_letter: CoverLetterContent

    @field_validator("recommendations", mode="before")
    @classmethod
    def _r(cls, v):
        return v or []


def extract_json(raw: str) -> dict:
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise InvalidAIResponse("no JSON object found")
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        raise InvalidAIResponse("malformed JSON") from None
    if not isinstance(data, dict):
        raise InvalidAIResponse("top-level value is not an object")
    return data


def parse_model_output(raw: str, model_cls: type[_Base]):
    data = extract_json(raw)
    try:
        return model_cls.model_validate(data)
    except ValidationError as exc:
        # Field paths and error types only: never echo input values (they may contain personal data).
        summary = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['type']}" for e in exc.errors()[:8])
        raise InvalidAIResponse(summary) from None


# ---------------------------------------------------------------------------- guardrails
def evidence_in_cv(evidence: str, cv_units: list[str], threshold: int = 82) -> bool:
    if not evidence.strip():
        return False
    ev = evidence.lower()
    return any(fuzz.partial_ratio(ev, u.lower()) >= threshold for u in cv_units if u)


GENERIC_AI_PHRASES = (
    "i am thrilled", "i am excited to", "passionate about leveraging", "delve", "in today's fast-paced",
    "testament to", "tapestry", "i am confident that my unique", "synergy", "game-changer",
)


def apply_recommendation_guardrails(result: GenerationResult, cv_text: str, gaps: list[str]) -> tuple[GenerationResult, list[str]]:
    """Enforce: no unsupported evidence, no gap presented as a qualification."""
    units = split_sentences(cv_text)
    notes: list[str] = []
    gap_set = {g.lower() for g in gaps}
    kept: list[Recommendation] = []
    for r in result.recommendations:
        if r.evidence and not evidence_in_cv(r.evidence, units):
            r = r.model_copy(update={"evidence": ""})
        if r.keyword.lower() in gap_set and r.classification in {"matched", "underrepresented", "recommended_keyword"}:
            r = r.model_copy(update={"classification": "gap", "evidence": "", "suggested_wording": ""})
        if r.classification in {"matched", "underrepresented", "recommended_keyword"} and not r.evidence:
            r = r.model_copy(update={"classification": "gap", "suggested_wording": ""})
        if r.classification == "improvement" and not r.evidence:
            continue
        if r.classification == "gap" and r.suggested_wording:
            r = r.model_copy(update={"suggested_wording": ""})
        kept.append(r)
    return result.model_copy(update={"recommendations": kept}), notes


def check_cover_letter(paragraphs: list[str], gaps: list[str]) -> list[str]:
    warnings = []
    body = "\n".join(paragraphs)
    claimed = [g for g in gaps if contains_term(body, g)]
    if claimed:
        warnings.append("The cover letter mentions skills that are not demonstrated in your CV (" +
                        ", ".join(sorted(set(claimed))[:5]) + "). Please verify or remove them before sending.")
    low = body.lower()
    hits = [p for p in GENERIC_AI_PHRASES if p in low]
    if hits:
        warnings.append("The letter may contain generic wording (" + ", ".join(hits[:3]) + "). Consider rewording.")
    return warnings
