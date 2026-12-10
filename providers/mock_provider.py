"""Offline mock provider for development and tests. Needs no API key and makes no network calls.

It is a deterministic stand-in: it reads the structured input block of the prompt and returns
schema-valid JSON built from the lexical hints. It is NOT real AI analysis and is labelled as such.
"""
from __future__ import annotations

import json
import re

from providers.base_provider import (
    InvalidModelResponse, LLMProvider, LLMResponse, ModelInfo, ProviderStatus,
)

MOCK_MODEL_ID = "mock/offline-demo"
_INPUT_RE = re.compile(r"<<<INPUT_JSON\n(.*)\nINPUT_JSON>>>", re.S)


class MockProvider(LLMProvider):
    name = "mock"
    display_name = "Mock provider (offline demo)"

    def __init__(self, fail_with: Exception | None = None, canned: list[str] | None = None):
        self.fail_with = fail_with
        self.canned = list(canned or [])
        self.calls: list[dict] = []

    @property
    def auto_model_id(self) -> str:
        return MOCK_MODEL_ID

    def list_available_models(self) -> list[ModelInfo]:
        return [ModelInfo(MOCK_MODEL_ID, "Mock model (offline demo)", self.name, True, None)]

    def check_connection(self) -> ProviderStatus:
        return self.get_provider_status()

    def get_provider_status(self) -> ProviderStatus:
        return ProviderStatus(self.name, True, "mock",
                              "Mock mode: results are generated offline from simple rules, not by an AI model.")

    def generate(self, messages, model, max_tokens, temperature=0.3, timeout=None) -> LLMResponse:
        if self.fail_with:
            raise self.fail_with
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        self.calls.append({"model": model, "chars": len(user)})
        if self.canned:
            return LLMResponse(self.canned.pop(0), model, self.name)
        m = _INPUT_RE.search(user)
        if not m:
            raise InvalidModelResponse()
        try:
            data = json.loads(m.group(1))
        except ValueError:
            raise InvalidModelResponse() from None
        task = data.get("task", "")
        if task == "analysis":
            out = _mock_analysis(data)
        elif task.startswith("generation"):
            out = _mock_generation(data)
        else:
            raise InvalidModelResponse()
        return LLMResponse(json.dumps(out), model, self.name)


def _mock_analysis(d: dict) -> dict:
    pre = d.get("precomputed", {})
    assessments = []
    for h in d.get("lexical_hints", []):
        status = h.get("lexical_status")
        level = {"exact": "direct", "synonym": "indirect", "fuzzy_hint": "indirect"}.get(status, "none")
        assessments.append({
            "skill": h["skill"],
            "importance": {"mandatory": "mandatory", "preferred": "preferred"}.get(h.get("importance"), "responsibility"),
            "evidence_level": level,
            "cv_evidence": h.get("candidate_evidence", "") if level != "none" else "",
            "job_context": h.get("job_mention", ""),
        })
    return {
        "job_title": pre.get("heuristic_title") or "",
        "employer": d.get("company", ""),
        "mandatory_requirements": pre.get("requirement_lines", [])[:8],
        "preferred_requirements": pre.get("preferred_lines", [])[:5],
        "responsibilities": pre.get("responsibility_lines", [])[:8],
        "candidate_name": pre.get("cv_name") or "",
        "candidate_summary": " ".join(pre.get("cv_summary_lines", [])[:2]),
        "achievements": pre.get("cv_achievement_candidates", [])[:6],
        "skill_assessments": assessments,
    }


def _mock_generation(d: dict) -> dict:
    a = d.get("analysis", {})
    sk = a.get("skill_assessments", [])
    recs = []
    if d.get("task") != "generation_cover_letter":
        for s in sk:
            high = s.get("importance") == "mandatory"
            lvl = s.get("evidence_level")
            ev = s.get("cv_evidence", "")
            if lvl == "direct":
                recs.append({"keyword": s["skill"], "priority": "High" if high else "Medium", "classification": "matched",
                             "evidence": ev, "reason": f"The advertisement asks for this: {s.get('job_context','')}"[:240],
                             "cv_section": "Skills / Experience", "suggested_wording": ""})
            elif lvl == "indirect":
                recs.append({"keyword": s["skill"], "priority": "High" if high else "Medium", "classification": "underrepresented",
                             "evidence": ev, "reason": "Related experience exists but the advertisement's wording is not used.",
                             "cv_section": "Experience", "suggested_wording": ""})
                recs.append({"keyword": s["skill"], "priority": "Medium", "classification": "recommended_keyword",
                             "evidence": ev, "reason": "Use the employer's terminology where it is factually accurate.",
                             "cv_section": "Skills", "suggested_wording": ""})
            else:
                recs.append({"keyword": s["skill"], "priority": "High" if high else "Low", "classification": "gap",
                             "evidence": "", "reason": f"Requested in the advertisement but not shown in the CV: {s.get('job_context','')}"[:240],
                             "cv_section": "", "suggested_wording": ""})
        for s in [x for x in sk if x.get("evidence_level") in ("direct", "indirect") and x.get("cv_evidence")][:3]:
            recs.append({"keyword": s["skill"], "priority": "Medium", "classification": "improvement",
                         "evidence": s["cv_evidence"], "reason": "Make this statement more specific (scope, tools, outcome) if accurate.",
                         "cv_section": "Experience", "suggested_wording": ""})
    title, company = d.get("job_title", "the role"), d.get("company", "your organisation")
    matched = [s for s in sk if s.get("evidence_level") in ("direct", "indirect") and s.get("cv_evidence")]
    paras = [
        f"I am writing to apply for the {title} position at {company}.",
        (a.get("candidate_summary") or "My background is set out in the attached CV.")[:400],
    ]
    for s in matched[:3]:
        paras.append(f"On {s['skill']}, my record shows the following: {s['cv_evidence']}")
    paras.append(f"I would welcome the opportunity to contribute to {company} and to discuss how my experience fits your requirements.")
    return {"recommendations": recs, "cover_letter": {"subject_line": f"Application for {title}", "paragraphs": paras}}
