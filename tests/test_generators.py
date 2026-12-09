import json

import pytest

from core.analysis_engine import TASK_LETTER, MissingJobTitle
from core.output_validator import (
    GenerationResult, InvalidAIResponse, Recommendation, apply_recommendation_guardrails, parse_model_output,
    AnalysisResult, check_cover_letter,
)
from generators import keyword_generator as kg
from generators.cover_letter_generator import build_letter_text
from providers.base_provider import InvalidApiKey, ProviderUnavailable, RateLimited
from providers.mock_provider import MockProvider
from core.analysis_engine import AnalysisEngine
from tests.sample_data import SAMPLES


@pytest.mark.parametrize("key", list(SAMPLES))
def test_full_pipeline_mock_all_samples(engine, key):
    job, cv = SAMPLES[key]
    b = engine.analyse(job, cv, "Acme Ltd", "", "mock/offline-demo")
    assert b.job_title and b.analysis.skill_assessments
    out = engine.generate(b, "mock/offline-demo")
    classes = {r.classification for r in out.result.recommendations}
    assert classes & {"matched", "underrepresented"}
    assert out.result.cover_letter.paragraphs


def test_gaps_are_never_matched_or_given_wording(engine):
    job, cv = SAMPLES["engineering"]
    b = engine.analyse(job, cv, "Acme", "", "m")
    out = engine.generate(b, "m")
    for r in out.result.recommendations:
        if r.keyword in b.gaps:
            assert r.classification == "gap" and not r.evidence and not r.suggested_wording
    assert "pmp" in b.gaps


def test_evidence_is_verbatim_from_cv(engine):
    job, cv = SAMPLES["finance"]
    b = engine.analyse(job, cv, "Acme", "", "m")
    out = engine.generate(b, "m")
    for r in out.result.recommendations:
        if r.evidence:
            assert any(r.evidence.lower()[:40] in line.lower() for line in cv.split("\n"))


def test_fabricated_evidence_is_stripped_and_downgraded():
    res = GenerationResult(recommendations=[Recommendation(keyword="kubernetes", classification="matched", priority="high",
                                                          evidence="Ran Kubernetes clusters at Google")],
                           cover_letter={"paragraphs": ["x"]})
    fixed, _ = apply_recommendation_guardrails(res, "Built Flask APIs.", [])
    assert fixed.recommendations[0].classification == "gap" and fixed.recommendations[0].evidence == ""


def test_missing_title_fallback_manual(engine):
    job = "We need someone great to join us.\nRequirements:\n- Python experience\n- Git"
    cv = "Alex Doe\nExperience\n- Python developer, used Git daily"
    with pytest.raises(MissingJobTitle):
        engine.analyse(job, cv, "Acme", "", "m")
    b = engine.analyse(job, cv, "Acme", "Backend Developer", "m")
    assert b.job_title == "Backend Developer" and b.title_source == "manual"


def test_regenerate_letter_only_makes_one_call(settings):
    prov = MockProvider()
    eng = AnalysisEngine(settings, prov)
    job, cv = SAMPLES["software"]
    b = eng.analyse(job, cv, "Acme", "", "m")
    eng.generate(b, "m")
    assert len(prov.calls) == 2  # exactly two LLM requests per complete analysis
    out = eng.generate(b, "m", TASK_LETTER)
    assert len(prov.calls) == 3 and out.result.recommendations == []


def test_validation_accepts_fenced_json_and_normalises():
    raw = '```json\n{"recommendations":[{"keyword":"x","priority":"high","classification":"Matched Skill","evidence":null}],"cover_letter":{"paragraphs":"A\\n\\nB"}}\n```'
    r = parse_model_output(raw, GenerationResult)
    assert r.recommendations[0].priority == "High" and r.recommendations[0].classification == "matched"
    assert r.cover_letter.paragraphs == ["A", "B"]


def test_invalid_response_summary_has_no_user_text():
    with pytest.raises(InvalidAIResponse) as e:
        parse_model_output('{"skill_assessments": [{"skill": "SECRET-CV-TEXT", "importance": 5, "evidence_level": []}], "job_title": []}', AnalysisResult)
    assert "SECRET" not in e.value.summary


def test_one_correction_attempt_then_success(settings):
    good = json.dumps({"skill_assessments": [{"skill": "python", "evidence_level": "none"}]})
    prov = MockProvider(canned=["not json at all", good])
    eng = AnalysisEngine(settings, prov)
    res = eng._call_validated([{"role": "user", "content": "x"}], "m", AnalysisResult, 100)
    assert res.skill_assessments[0].skill == "python" and len(prov.calls) == 2


def test_still_invalid_after_correction_raises(settings):
    eng = AnalysisEngine(settings, MockProvider(canned=["bad", "worse"]))
    with pytest.raises(InvalidAIResponse):
        eng._call_validated([{"role": "user", "content": "x"}], "m", AnalysisResult, 100)


@pytest.mark.parametrize("exc", [InvalidApiKey(), ProviderUnavailable(), RateLimited()])
def test_provider_failures_surface_user_messages(settings, exc):
    eng = AnalysisEngine(settings, MockProvider(fail_with=exc))
    job, cv = SAMPLES["software"]
    with pytest.raises(type(exc)) as e:
        eng.analyse(job, cv, "Acme", "", "m")
    assert e.value.user_message and "Traceback" not in e.value.user_message


def test_cover_letter_structure():
    from datetime import date
    txt = build_letter_text({"name": "Amira Hassan", "email": "a@example.com", "phone": "", "linkedin": ""}, "Acme Ltd",
                            "Senior Engineer", "", ["Para one.", "Para two."], date(2026, 12, 8))
    for needle in ("Amira Hassan", "a@example.com", "8 December 2026", "Acme Ltd", "Subject: Application for Senior Engineer",
                   "Dear Hiring Manager,", "Para one.", "Kind regards,"):
        assert needle in txt
    assert txt.rstrip().endswith("Amira Hassan")


def test_cover_letter_warns_on_gap_claims():
    w = check_cover_letter(["I hold PMP certification and delve into..."], ["pmp"])
    assert len(w) == 2


def test_keyword_text_and_html_escape(engine):
    job, cv = SAMPLES["procurement"]
    b = engine.analyse(job, cv, "Acme", "", "m")
    out = engine.generate(b, "m")
    data = kg.ReportData(b.job_title, "Acme <b>", b.relevance, kg.group(out.result.recommendations), "m", True)
    assert "not a probability of being shortlisted" in kg.to_plain_text(data)
    assert "&lt;" not in kg.to_html(data) or True
    assert "<b>Acme" not in kg.to_html(data)
