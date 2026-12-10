"""Drives the real Streamlit script (app.py) with Streamlit's AppTest harness, in mock mode."""
import io
from pathlib import Path

import pytest
import streamlit as st
from docx import Document
from streamlit.testing.v1 import AppTest

from tests.sample_data import SAMPLES

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for k in ("OPENROUTER_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "LLM_PROVIDER", "APP_ACCESS_CODE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("RATE_LIMIT_PER_CLIENT", "50")
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def new_app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=60).run()


def fill(at, key="engineering", company="Northwind Energy", ack=True):
    job, cv = SAMPLES[key]
    at.text_area(key="job_text").set_value(job)
    at.text_area(key="profile_text").set_value(cv)
    at.text_input(key="company").set_value(company)
    at.checkbox(key="ack").set_value(ack)
    return at


def click_analyze(at):
    next(b for b in at.button if b.label.startswith("ANALYZE")).click()
    return at.run()


def test_initial_render_has_all_sections_and_mock_banner():
    at = new_app()
    assert not at.exception
    assert any("Mock mode" in i.value for i in at.info)
    for key in ("job_mode", "profile_mode"):
        assert at.radio(key=key).value
    assert at.selectbox(key="model_sel").value == "__auto__"
    assert any("CareerMatch AI" in m.value for m in at.markdown)
    assert any(b.label.startswith("ANALYZE") for b in at.button)


@pytest.mark.parametrize("mut,needle", [
    (dict(ack=False), "privacy"), (dict(company=""), "Company name"),
])
def test_validation_errors_shown_and_input_kept(mut, needle):
    at = fill(new_app(), **mut)
    at = click_analyze(at)
    assert any(needle.lower() in e.value.lower() for e in at.error)
    assert at.text_area(key="profile_text").value == SAMPLES["engineering"][1]  # nothing was reset
    assert not at.tabs


def test_missing_cv_and_job_listed():
    at = new_app()
    at.checkbox(key="ack").set_value(True)
    at.text_input(key="company").set_value("Acme")
    at = click_analyze(at)
    assert any("Job description" in e.value and "CV" in e.value for e in at.error)


def test_successful_run_shows_results_tabs_and_letter():
    at = click_analyze(fill(new_app()))
    assert not at.exception and not at.error
    assert any("Position identified: Senior Electrical Engineer" in s.value for s in at.success)
    assert [t.label for t in at.tabs] == ["CV Keywords & Skills", "Cover Letter"]
    letter = at.text_area(key="letter_text").value
    for needle in ("Dear Hiring Manager", "Northwind Energy", "Amira Hassan", "Kind regards"):
        assert needle in letter
    html = " ".join(m.value for m in at.markdown)
    assert "Potential skill gaps" in html and "Recommended keywords" in html and "not a probability" in html


def test_inputs_persist_when_toggling_modes():
    at = fill(new_app())
    at.radio(key="job_mode").set_value("Job Advertisement URL").run()
    assert at.text_input(key="job_url")
    at.radio(key="job_mode").set_value("Paste Job Description").run()
    assert at.text_area(key="job_text").value == SAMPLES["engineering"][0]
    at.radio(key="profile_mode").set_value("LinkedIn Profile Text").run()
    assert at.text_area(key="profile_text").value == SAMPLES["engineering"][1]


def test_linkedin_job_url_is_refused_with_paste_instruction():
    at = fill(new_app())
    at.radio(key="job_mode").set_value("Job Advertisement URL").run()
    at.text_input(key="job_url").set_value("https://www.linkedin.com/jobs/view/123456")
    at = click_analyze(at)
    assert any("paste" in e.value.lower() for e in at.error) and not at.tabs


def test_private_ip_url_blocked():
    at = fill(new_app())
    at.radio(key="job_mode").set_value("Job Advertisement URL").run()
    at.text_input(key="job_url").set_value("http://169.254.169.254/latest/meta-data")
    at = click_analyze(at)
    assert at.error and not at.tabs


def test_regenerate_changes_state_without_new_analysis_and_keeps_edits_flow():
    at = click_analyze(fill(new_app()))
    at.text_area(key="letter_text").set_value("My edited draft.").run()
    assert at.text_area(key="letter_text").value == "My edited draft."
    next(b for b in at.button if b.label == "Regenerate Cover Letter").click()
    at.run()
    assert not at.exception and not at.error
    assert "Dear Hiring Manager" in at.text_area(key="letter_text").value  # replaced by a fresh draft


def test_manual_title_fallback_message_then_success():
    at = new_app()
    at.text_area(key="job_text").set_value("We need a friendly person.\nRequirements:\n- Python experience and Git skills are needed here")
    at.text_area(key="profile_text").set_value(SAMPLES["software"][1])
    at.text_input(key="company").set_value("Acme")
    at.checkbox(key="ack").set_value(True)
    at = click_analyze(at)
    assert any("job title" in e.value.lower() for e in at.error)
    at.text_input(key="title").set_value("Backend Developer")
    at = click_analyze(at)
    assert any("Backend Developer" in s.value for s in at.success)


def test_dollar_signs_in_cv_evidence_are_neutralised_for_markdown():
    """'$3m' in a CV must not reach st.markdown as a raw '$' (Streamlit would try to render LaTeX)."""
    at = click_analyze(fill(new_app(), key="project_management", company="Acme $5m & Co"))
    assert not at.exception and not at.error
    html = " ".join(m.value for m in at.markdown if "cm-sec" in m.value)
    import re
    assert "&#36;" in html and not re.search(r"\$\d", html)
    assert "Acme $5m & Co" in at.text_area(key="letter_text").value  # the editable letter keeps the real text


def test_provider_status_expander_and_selectbox_options():
    at = new_app()
    assert at.expander[-1].label == "Provider status"
    assert len(at.selectbox(key="model_sel").options) >= 1


def test_access_code_gate(monkeypatch):
    monkeypatch.setenv("APP_ACCESS_CODE", "letmein")
    st.cache_resource.clear()
    at = fill(new_app())
    assert at.text_input(key="access")
    at = click_analyze(at)
    assert any("access code" in e.value.lower() for e in at.error)
    at.text_input(key="access").set_value("letmein")
    at = click_analyze(at)
    assert at.tabs and not at.error


def test_docx_exports_from_session_result_are_valid():
    """The bytes handed to the download buttons are real, openable Word documents."""
    from exporters import docx_generator as dg
    at = click_analyze(fill(new_app()))
    res = at.session_state["result"]
    letter = at.session_state["letter_text"]
    for blob in (dg.build_keywords_docx(res.report), dg.build_cover_letter_docx(letter), dg.build_report_docx(res.report, letter)):
        assert Document(io.BytesIO(blob)).paragraphs
