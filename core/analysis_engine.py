"""Orchestrates the two-request pipeline: (1) analysis, (2) output generation."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Callable

from config import Settings
from core import cv_parser, job_parser
from core.output_validator import (
    AnalysisResult, GenerationResult, InvalidAIResponse, apply_recommendation_guardrails,
    check_cover_letter, evidence_in_cv, parse_model_output,
)
from core.skill_extractor import extract_job_skills
from core.skill_matcher import SkillMatcher, relevance_score
from core.text_cleaner import split_sentences, truncate
from generators import prompt_manager
from providers.base_provider import LLMProvider

log = logging.getLogger("careermatch.engine")
Progress = Callable[[str], None]

TASK_BOTH = "generation_both"
TASK_LETTER = "generation_cover_letter"
_TASK_TEXT = {
    TASK_BOTH: "Task: using the structured analysis, produce (1) CV keyword and skills recommendations and (2) the cover letter content.",
    TASK_LETTER: "Task: produce ONLY the cover letter content. Return an empty list for \"recommendations\". Vary the wording from earlier drafts.",
}


class MissingJobTitle(Exception):
    pass


@dataclass
class AnalysisBundle:
    job_title: str
    title_source: str
    company: str
    analysis: AnalysisResult
    relevance: dict
    cv_info: dict
    cv_text: str
    gaps: list[str] = field(default_factory=list)
    model_label: str = ""
    models_used: list[str] = field(default_factory=list)


@dataclass
class GeneratedOutputs:
    result: GenerationResult
    warnings: list[str] = field(default_factory=list)
    models_used: list[str] = field(default_factory=list)


def _precomputed(job_text: str, cv_text: str, pjob: job_parser.ParsedJob, pcv: cv_parser.ParsedCV) -> dict:
    ach = [u for u in pcv.units if re.search(r"\d|%|\b(reduced|increased|delivered|saved|led|improved|achieved|completed)\b", u, re.I)]
    return {
        "heuristic_title": pjob.title or "",
        "requirement_lines": [truncate(x, 200) for x in pjob.sections.get("requirements", [])[:10]],
        "preferred_lines": [truncate(x, 200) for x in pjob.sections.get("preferred", [])[:6]],
        "responsibility_lines": [truncate(x, 200) for x in pjob.sections.get("responsibilities", [])[:10]],
        "cv_name": pcv.name or "",
        "cv_summary_lines": [truncate(x, 250) for x in pcv.sections.get("summary", [])[:3]],
        "cv_achievement_candidates": [truncate(x, 220) for x in ach[:8]],
    }


class AnalysisEngine:
    def __init__(self, settings: Settings, provider: LLMProvider, matcher: SkillMatcher | None = None):
        self.s, self.provider = settings, provider
        self.matcher = matcher or SkillMatcher()

    # ---------------------------------------------------------------- LLM call + correction
    def _call_validated(self, messages: list[dict], model: str, model_cls, max_tokens: int, used: list[str] | None = None):
        used = used if used is not None else []
        resp = self.provider.generate(messages, model, max_tokens, temperature=0.3)
        used.append(f"{resp.provider}: {resp.model}")
        try:
            return parse_model_output(resp.text, model_cls)
        except InvalidAIResponse as first:
            log.info("Invalid model output (%s); attempting one correction", first.summary[:120])
            shape = "{...same JSON structure as requested...}"
            fix = prompt_manager.render("correction_prompt", ERRORS=first.summary, SHAPE=shape,
                                        PREVIOUS=resp.text[:6000])
            resp2 = self.provider.generate(fix, model, max_tokens, temperature=0.0)
            used.append(f"{resp2.provider}: {resp2.model}")
            return parse_model_output(resp2.text, model_cls)  # raises InvalidAIResponse if still bad

    # ---------------------------------------------------------------- request 1
    def analyse(self, job_text: str, cv_text: str, company: str, manual_title: str, model: str,
                progress: Progress | None = None, model_label: str = "") -> AnalysisBundle:
        say = progress or (lambda _m: None)
        say("Reading the job advertisement and CV...")
        pjob, pcv = job_parser.parse_job(job_text), cv_parser.parse_cv(cv_text)
        cv_units = pcv.units
        job_skills = extract_job_skills(job_text)
        hints = []
        for js in job_skills[:30]:
            m = self.matcher.match(js.skill, cv_text, cv_units)
            h = m.to_hint()
            h.update(importance=js.importance, job_mention=truncate(js.mention, 200))
            hints.append(h)
        say("Step 1 of 2: matching requirements against your experience...")
        payload = {"task": "analysis", "company": company, "job_text": job_text, "cv_text": cv_text,
                   "precomputed": _precomputed(job_text, cv_text, pjob, pcv), "lexical_hints": hints}
        msgs = prompt_manager.render_input("analysis_prompt", payload)
        used: list[str] = []
        analysis: AnalysisResult = self._call_validated(msgs, model, AnalysisResult, self.s.max_output_tokens, used)

        title, source = self._resolve_title(pjob, analysis, manual_title)
        say("Verifying evidence against your CV...")
        gaps = self._reconcile(analysis, cv_text, cv_units)
        entries = []
        for a in analysis.skill_assessments:
            m = self.matcher.match(a.skill, cv_text, cv_units)
            entries.append({"importance": "mandatory" if a.importance == "mandatory" else "preferred" if a.importance == "preferred" else "general",
                            "exact": m.exact, "synonym": m.exact or m.synonym,
                            "context": {"direct": 1.0, "indirect": 0.5, "none": 0.0}[a.evidence_level]})
        rel = relevance_score(entries, self.s.normalised_weights)
        info = {"name": pcv.name or analysis.candidate_name or "", "email": pcv.email or "",
                "phone": pcv.phone or "", "linkedin": pcv.linkedin or ""}
        return AnalysisBundle(title, source, company, analysis, rel, info, cv_text, gaps, model_label, used)

    def _resolve_title(self, pjob, analysis: AnalysisResult, manual: str) -> tuple[str, str]:
        if pjob.title and pjob.title_source == "label":
            return pjob.title, "advertisement"
        if analysis.job_title:
            return analysis.job_title, "advertisement"
        if pjob.title:
            return pjob.title, "advertisement"
        if manual.strip():
            return manual.strip(), "manual"
        raise MissingJobTitle()

    def _reconcile(self, analysis: AnalysisResult, cv_text: str, cv_units: list[str]) -> list[str]:
        """Make the model's evidence claims verifiable; returns the list of gap skills."""
        gaps = []
        for a in analysis.skill_assessments:
            m = self.matcher.match(a.skill, cv_text, cv_units)
            if a.evidence_level != "none" and not evidence_in_cv(a.cv_evidence, cv_units):
                if m.exact or m.synonym:
                    a.cv_evidence = m.evidence
                else:
                    a.evidence_level, a.cv_evidence = "none", ""
            if a.evidence_level == "none" and (m.exact or m.synonym) and m.evidence:
                a.evidence_level, a.cv_evidence = "indirect", m.evidence
            if a.evidence_level == "none":
                gaps.append(a.skill.lower())
        return gaps

    # ---------------------------------------------------------------- request 2
    def generate(self, bundle: AnalysisBundle, model: str, task: str = TASK_BOTH,
                 progress: Progress | None = None) -> GeneratedOutputs:
        (progress or (lambda _m: None))("Step 2 of 2: writing recommendations and cover letter...")
        a = bundle.analysis
        payload = {"task": task, "job_title": bundle.job_title, "company": bundle.company,
                   "analysis": json.loads(a.model_dump_json()), "candidate_has_name": bool(bundle.cv_info.get("name"))}
        msgs = prompt_manager.render_input("generation_prompt", payload, TASK_INSTRUCTION=_TASK_TEXT[task])
        used: list[str] = []
        result: GenerationResult = self._call_validated(msgs, model, GenerationResult, self.s.max_output_tokens, used)
        result, _ = apply_recommendation_guardrails(result, bundle.cv_text, bundle.gaps)
        warnings = check_cover_letter(result.cover_letter.paragraphs, bundle.gaps)
        return GeneratedOutputs(result, warnings, used)
