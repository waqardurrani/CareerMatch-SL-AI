"""CareerMatch AI - Streamlit application entry point (Streamlit Community Cloud ready).

Run locally:  streamlit run streamlit_app.py   ->  http://localhost:8501
"""
from __future__ import annotations

import html
import json
import logging
import os
import uuid

import streamlit as st
import streamlit.components.v1 as components

from config import Settings, load_settings
from core.analysis_engine import TASK_BOTH, TASK_LETTER, AnalysisEngine, MissingJobTitle
from core.output_validator import InvalidAIResponse
from exporters import docx_generator
from generators import keyword_generator as kg
from generators.cover_letter_generator import build_letter_text
from providers.base_provider import LLMProvider, ProviderError
from providers.mock_provider import MOCK_MODEL_ID, MockProvider
from providers.model_registry import AUTO_VALUE, ModelRegistry
from providers.openrouter_provider import OpenRouterProvider
from security import input_validation as iv
from security.privacy import ACK_LABEL, PRIVACY_NOTICE
from security.rate_limiter import RateLimitExceeded, RateLimiter

log = logging.getLogger("careermatch.app")
MOCK_VALUE = "__mock__"
TAGLINE = "Your experience. Their requirements. A better application."
JOB_PASTE, JOB_URL = "Paste Job Description", "Job Advertisement URL"
PROF_CV, PROF_LI = "CV Text", "LinkedIn Profile Text"

# Session-state keys that hold analysis results (cleared at the start of every new analysis).
RESULT_KEYS = ("bundle", "report", "kw_html", "kw_text", "letter_text", "warnings")

CSS = """
<style>
div.block-container {max-width: 1120px; padding-top: 2rem;}
.cm-hero h1 {color:#0f1f3d; font-size:2.1rem; margin:0 0 .2rem 0; letter-spacing:-.02em;}
.cm-hero p {color:#475569; margin:0; font-size:1.05rem;}
.cm-warn {background:#fffbeb; border:1px solid #fde68a; color:#92400e; border-radius:12px; padding:10px 14px; margin:8px 0;}
.cm-score {background:#fff; border:1px solid #dbeafe; border-left:5px solid #2563eb; border-radius:12px; padding:12px 16px; margin-bottom:10px; color:#0f1f3d;}
.cm-score span {display:block; color:#64748b; font-size:.85rem; margin-top:2px;}
.cm-sec {background:#fff; border:1px solid #e2e8f0; border-radius:14px; padding:12px 16px; margin:12px 0;}
.cm-sec h3 {color:#0f1f3d; margin:0 0 6px 0; font-size:1.02rem; padding:0;} .cm-sec h3 small {color:#64748b; font-weight:500; margin-left:6px;}
.cm-matched_high {border-left:5px solid #16a34a;} .cm-matched_other {border-left:5px solid #86efac;}
.cm-underrepresented {border-left:5px solid #f59e0b;} .cm-recommended_keyword {border-left:5px solid #2563eb;}
.cm-gap {border-left:5px solid #dc2626;} .cm-improvement {border-left:5px solid #64748b;}
.cm-note {color:#92400e; font-size:.85rem; margin:0 0 6px 0;} .cm-empty {color:#94a3b8; font-size:.9rem; margin:0;}
.cm-item {border-top:1px solid #f1f5f9; padding:8px 0; color:#1e293b;} .cm-head {display:flex; gap:8px; align-items:center;}
.cm-row {font-size:.9rem; color:#334155; margin-top:3px;} .cm-row span {color:#64748b; font-weight:600; margin-right:6px;}
.cm-badge {font-size:.72rem; padding:2px 8px; border-radius:999px; font-weight:600;}
.cm-high {background:#dcfce7; color:#166534;} .cm-med {background:#fef3c7; color:#92400e;} .cm-low {background:#e2e8f0; color:#475569;}
@media (max-width: 640px) {.cm-hero h1 {font-size:1.6rem;}}
</style>
"""


# ------------------------------------------------------------------------------ wiring
class AppContext:
    """Process-wide objects shared by all sessions (provider, model registry, rate limiter)."""

    def __init__(self, settings: Settings, provider: LLMProvider | None = None):
        self.s = settings
        self.provider = provider or build_provider(settings)
        self.registry = ModelRegistry(self.provider, settings)
        self.mock = self.provider if isinstance(self.provider, MockProvider) else (
            MockProvider() if settings.enable_mock_in_ui else None)
        self.engine = AnalysisEngine(settings, self.provider)
        self.mock_engine = AnalysisEngine(settings, self.mock) if self.mock else None
        self.limiter = RateLimiter(settings.rate_limit_per_client, settings.rate_limit_window_seconds,
                                   settings.global_rate_limit_per_hour, settings.max_concurrent_analyses)

    def pick(self, selection: str | None) -> tuple[AnalysisEngine, str, str, bool]:
        """Return (engine, model_id, label, is_mock)."""
        if selection == MOCK_VALUE and self.mock_engine:
            return self.mock_engine, MOCK_MODEL_ID, "Mock model via Mock provider", True
        model = self.registry.resolve(selection)
        is_mock = isinstance(self.provider, MockProvider)
        return self.engine, model, self.registry.describe(selection), is_mock

    def choices(self) -> list[tuple[str, str]]:
        ch = self.registry.choices()
        if self.mock and not isinstance(self.provider, MockProvider):
            ch.append(("Mock provider (offline demo, not AI)", MOCK_VALUE))
        return ch


def build_provider(s: Settings) -> LLMProvider:
    choice = s.llm_provider
    if choice == "mock" or (choice == "auto" and not s.has_api_key):
        return MockProvider()
    return OpenRouterProvider(s)


def _load_streamlit_secrets_into_env() -> None:
    """Streamlit Cloud exposes top-level secrets as env vars already; this also covers local
    `.streamlit/secrets.toml` files. Real environment variables always win."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)):
                os.environ.setdefault(str(key), str(value))
    except Exception:  # noqa: BLE001 - no secrets file configured: perfectly fine (mock mode)
        pass


@st.cache_resource(show_spinner="Starting CareerMatch AI...")
def get_context() -> AppContext:
    _load_streamlit_secrets_into_env()
    settings = load_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return AppContext(settings)


def _client_id() -> str:
    """Best-effort visitor identity for rate limiting: forwarded IP if available, else the session."""
    try:
        fwd = st.context.headers.get("x-forwarded-for", "")
        if fwd.split(",")[0].strip():
            return fwd.split(",")[0].strip()
    except Exception:  # noqa: BLE001 - older Streamlit / no request context
        pass
    return st.session_state.setdefault("_session_client_id", uuid.uuid4().hex)


# ------------------------------------------------------------------------------ small UI helpers
def copy_button(text: str, label: str, key: str) -> None:
    """A real 'copy to clipboard' button (st.button cannot run JavaScript)."""
    payload = json.dumps(text).replace("</", "<\\/")
    lab = html.escape(label)
    try:
        components.html(
            f"""
<button id="b{key}" style="width:100%;padding:.45rem .75rem;border:1px solid #cbd5e1;border-radius:.5rem;
background:#fff;color:#0f1f3d;font:500 14px system-ui,Segoe UI,Arial,sans-serif;cursor:pointer;">{lab}</button>
<script>
const text = {payload};
const btn = document.getElementById("b{key}");
function fallback() {{
  const ta = document.createElement("textarea"); ta.value = text; document.body.appendChild(ta);
  ta.select(); let ok = false; try {{ ok = document.execCommand("copy"); }} catch (e) {{}}
  document.body.removeChild(ta); return ok;
}}
btn.addEventListener("click", async () => {{
  let ok = false;
  try {{ await navigator.clipboard.writeText(text); ok = true; }} catch (e) {{ ok = fallback(); }}
  const old = btn.textContent; btn.textContent = ok ? "Copied!" : "Copy failed - select the text and press Ctrl+C";
  setTimeout(() => btn.textContent = old, 2000);
}});
</script>""",
            height=46,
        )
    except Exception:  # noqa: BLE001 - never block the page; the text box above can still be copied manually
        st.caption("Select the text and press Ctrl+C to copy.")


def _flash(kind: str, text: str) -> None:
    """Queue a message to be shown once after the next rerun."""
    st.session_state["flash"] = (kind, text)


def _show_message(kind: str, text: str) -> None:
    {"ok": st.success, "err": st.error, "warn": st.warning, "info": st.info}[kind](text)


# ------------------------------------------------------------------------------ analysis
def run_analysis(ctx: AppContext, f: dict) -> None:
    """Validate the form values `f`, call the engine, and store results in session state.
    Every failure path shows a safe message and returns; the user's inputs are never cleared."""
    s = ctx.s
    ss = st.session_state
    for k in RESULT_KEYS:
        ss.pop(k, None)
    ss.pop("flash", None)

    def fail(text: str) -> None:
        st.error(text)

    cid = _client_id()
    try:
        if not iv.check_access_code(f["access"], s.app_access_code):
            return fail("Invalid access code.")
        if not f["ack"]:
            return fail("Please read the privacy notice and tick the acknowledgement box before continuing.")
        missing = []
        company = iv.sanitize_text(f["company"])
        if not company:
            missing.append("Company name")
        profile = iv.sanitize_text(f["profile"])
        if not profile:
            missing.append("CV / LinkedIn profile text")
        job = ""
        if f["job_mode"] == JOB_PASTE:
            job = iv.sanitize_text(f["job_text"])
            if not job:
                missing.append("Job description")
        elif not (f["job_url"] or "").strip():
            missing.append("Job advertisement URL")
        if missing:
            return fail("Please complete the required field(s): " + ", ".join(missing) + ". Your input has been kept.")
        if len(company) > 120:
            return fail("Company name is too long (maximum 120 characters).")
        if iv.looks_like_only_url(profile):
            return fail("A profile link on its own cannot be read. Please paste your CV or LinkedIn profile text. "
                        "Links are never visited.")
        if f["job_mode"] != JOB_PASTE:
            with st.spinner("Retrieving the job advertisement..."):
                job = iv.fetch_job_page(f["job_url"], s.fetch_timeout_seconds, s.fetch_max_bytes, s.fetch_max_redirects)
        iv.validate_length(job, s.max_job_chars, "The job description", 80)
        iv.validate_length(profile, s.max_cv_chars, "The CV text", 80)
        linkedin = (f["li_url"] or "").strip()
        if linkedin and (not iv.is_linkedin_url(linkedin) or "/in/" not in linkedin):
            return fail("The LinkedIn profile URL does not look like a LinkedIn profile link. Leave it empty or correct it.")
        ctx.limiter.check(cid)
    except iv.ValidationError as e:
        return fail(str(e))
    except RateLimitExceeded as e:
        return fail(str(e))
    except Exception as e:  # noqa: BLE001 - never leak internals
        log.error("Pre-processing failure: %s", type(e).__name__)
        return fail("Something went wrong while checking your input. Please try again.")

    engine, model, label, is_mock = ctx.pick(f["model"])
    if not ctx.limiter.acquire_slot():
        ctx.limiter.release_credit(cid)
        return fail("The service is busy with other requests. Please try again in a minute.")
    try:
        with st.status("Starting analysis...", expanded=True) as status:
            def progress(msg: str) -> None:
                status.update(label=msg)
                st.write(msg)

            try:
                bundle = engine.analyse(job, profile, company, f["title"] or "", model, progress=progress, model_label=label)
                if linkedin:
                    bundle.cv_info["linkedin"] = linkedin
                out = engine.generate(bundle, model, TASK_BOTH, progress=progress)
            except BaseException:
                status.update(label="Analysis stopped", state="error", expanded=False)
                raise
            status.update(label="Analysis complete", state="complete", expanded=False)
        report = kg.ReportData(bundle.job_title, company, bundle.relevance, kg.group(out.result.recommendations), label, is_mock)
        letter_text = build_letter_text(bundle.cv_info, company, bundle.job_title, out.result.cover_letter.subject_line,
                                        out.result.cover_letter.paragraphs)
        warns = list(out.warnings)
        if not bundle.cv_info.get("name"):
            warns.append("Your name could not be detected in the CV; replace [Your Name] in the letter.")
        if bundle.title_source == "manual":
            warns.append("The job title was not found in the advertisement, so the title you entered was used.")
        ss.update(bundle=bundle, report=report, kw_html=kg.to_html(report), kw_text=kg.to_plain_text(report),
                  letter_text=letter_text, warnings=warns)
        _flash("ok", f"Done. Position identified: {bundle.job_title}. Model: {label}.")
    except MissingJobTitle:
        ctx.limiter.release_credit(cid)
        fail("We could not identify the job title in the advertisement. Please type it into the optional "
             "'Job title' field and run again.")
    except ProviderError as e:
        fail(e.user_message)
    except InvalidAIResponse:
        fail("The AI model returned a response that could not be validated, even after one correction attempt. "
             "Please try again or choose another model.")
    except Exception as e:  # noqa: BLE001
        log.error("Analysis failure: %s", type(e).__name__)
        fail("An unexpected error occurred. Please try again.")
    finally:
        ctx.limiter.release_slot()


def run_regenerate(ctx: AppContext, model_sel: str) -> None:
    ss = st.session_state
    bundle = ss.get("bundle")
    if bundle is None:
        _flash("err", "Run an analysis first.")
        st.rerun()
    cid = _client_id()
    try:
        ctx.limiter.check(cid)
    except RateLimitExceeded as e:
        _flash("err", str(e))
        st.rerun()
    engine, model, _label, _ = ctx.pick(model_sel)
    if not ctx.limiter.acquire_slot():
        ctx.limiter.release_credit(cid)
        _flash("err", "The service is busy. Please try again shortly.")
        st.rerun()
    try:
        with st.spinner("Rewriting the cover letter..."):
            out = engine.generate(bundle, model, TASK_LETTER)
        ss["pending_letter"] = build_letter_text(bundle.cv_info, bundle.company, bundle.job_title,
                                                 out.result.cover_letter.subject_line, out.result.cover_letter.paragraphs)
        note = " ".join(out.warnings)
        _flash("ok", "Cover letter regenerated without repeating the CV analysis." + (f" {note}" if note else ""))
    except ProviderError as e:
        _flash("err", e.user_message)
    except InvalidAIResponse:
        _flash("err", "The AI model returned an invalid response. Please try again.")
    except Exception as e:  # noqa: BLE001
        log.error("Regeneration failure: %s", type(e).__name__)
        _flash("err", "An unexpected error occurred. Please try again.")
    finally:
        ctx.limiter.release_slot()
    st.rerun()


def _docx(kind: str, report, letter_text: str) -> bytes | None:
    try:
        if kind == "kw":
            return docx_generator.build_keywords_docx(report)
        if kind == "letter":
            return docx_generator.build_cover_letter_docx(letter_text or "")
        return docx_generator.build_report_docx(report, letter_text or "")
    except Exception as e:  # noqa: BLE001
        log.error("DOCX failure: %s", type(e).__name__)
        return None


DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def download_button(label: str, kind: str, filename: str, report, letter_text: str, **kw) -> None:
    data = _docx(kind, report, letter_text)
    if data is None:
        st.error("The Word document could not be created. Please try again.")
        return
    st.download_button(label, data=data, file_name=filename, mime=DOCX_MIME, key=f"dl_{kind}", **kw)


# ------------------------------------------------------------------------------ page
def render_results(ctx: AppContext, model_sel: str) -> None:
    ss = st.session_state
    st.divider()
    for w in ss.get("warnings", []):
        st.html(f'<div class="cm-warn">{html.escape(w)}</div>')
    tab_kw, tab_letter = st.tabs(["CV Keywords & Skills", "Cover Letter"])
    with tab_kw:
        st.html(ss["kw_html"])
        with st.expander("Copy-ready plain text (editable)"):
            st.text_area("Keywords and skills (plain text)", key="kw_text", height=340, label_visibility="collapsed")
        c1, c2 = st.columns(2)
        with c1:
            copy_button(ss.get("kw_text", ""), "Copy Recommendations", "kw")
        with c2:
            download_button("Download Keywords & Skills (.DOCX)", "kw", "CareerMatch_Keywords_and_Skills.docx",
                            ss["report"], ss.get("letter_text", ""))
    with tab_letter:
        st.text_area("Cover letter (editable)", key="letter_text", height=560)
        c1, c2, c3 = st.columns(3)
        with c1:
            copy_button(ss.get("letter_text", ""), "Copy Cover Letter", "letter")
        with c2:
            regen = st.button("Regenerate Cover Letter")
        with c3:
            download_button("Download Cover Letter (.DOCX)", "letter", "CareerMatch_Cover_Letter.docx",
                            ss["report"], ss.get("letter_text", ""))
    download_button("Download Complete Report (.DOCX)", "all", "CareerMatch_Complete_Report.docx",
                    ss["report"], ss.get("letter_text", ""), type="secondary")
    st.caption("Word files are generated in memory for you to download; nothing is written to the server's disk.")
    if regen:
        run_regenerate(ctx, model_sel)


def main() -> None:
    st.set_page_config(page_title="CareerMatch AI", page_icon="🎯", layout="wide")
    st.html(CSS)
    ss = st.session_state

    # Streamlit drops the value of a widget that is not rendered in a run (e.g. the job-text box while
    # the URL mode is selected). Re-assigning the value keeps what the user typed.
    for key in ("job_text", "job_url"):
        if key in ss:
            ss[key] = ss[key]
    # A regenerated letter is applied here, before the text area widget is created (widget state
    # cannot be changed after the widget has been drawn in the same run).
    if "pending_letter" in ss:
        ss["letter_text"] = ss.pop("pending_letter")

    ctx = get_context()
    s = ctx.s
    status = ctx.provider.get_provider_status()

    st.html(f'<div class="cm-hero"><h1>CareerMatch AI</h1><p>{html.escape(TAGLINE)}</p></div>')
    if status.mode == "mock":
        st.info("Mock mode is active: no AI key is configured, so results come from simple offline rules. "
                "Set OPENROUTER_API_KEY for real AI output.")
    elif not status.available:
        st.error(f"AI model service unavailable: {status.message}")

    with st.container(border=True):
        st.subheader("1 · Job advertisement")
        job_mode = st.radio("Job source", [JOB_PASTE, JOB_URL], horizontal=True, label_visibility="collapsed", key="job_mode")
        if job_mode == JOB_PASTE:
            st.text_area("Job description", height=280, key="job_text", placeholder="Paste the full job advertisement here...")
        else:
            st.text_input("Job advertisement URL", key="job_url", placeholder="https://company.com/careers/job-123",
                          help="Public pages only. LinkedIn job pages are never fetched automatically - paste the text instead.")
            st.caption("Public pages only. LinkedIn job pages are never fetched automatically - paste the text instead.")

    with st.container(border=True):
        st.subheader("2 · Professional profile")
        prof_mode = st.radio("Profile source", [PROF_CV, PROF_LI], horizontal=True, label_visibility="collapsed", key="prof_mode")
        st.text_area("CV or LinkedIn profile text", height=280, key="prof_text",
                     placeholder="Paste your CV, or your LinkedIn About, Experience and Skills text, here...")
        st.caption("Paste your CV here." if prof_mode == PROF_CV else
                   "Paste your LinkedIn About, Experience and Skills text here.")
        st.text_input("LinkedIn profile URL (optional, reference only)", key="li_url",
                      placeholder="https://www.linkedin.com/in/your-name",
                      help="Used only as a reference on your letter. It is never visited - paste your profile text above.")

    with st.container(border=True):
        st.subheader("3 · Application details")
        c1, c2 = st.columns(2)
        with c1:
            st.text_input("Company name *", key="company", placeholder="e.g. Northwind Energy")
        with c2:
            st.text_input("Job title (optional)", key="title_in",
                          help="Used only if the title cannot be found in the advertisement.")

    with st.container(border=True):
        st.subheader("4 · AI model")
        labels = {value: label for label, value in ctx.choices()}
        model_sel = st.selectbox("Model", list(labels), format_func=labels.get, key="model_sel",
                                 help="Only free models are offered. No paid fallback exists.")
        st.markdown(f"Selected: **{ctx.pick(model_sel)[2]}**")
        if not ctx.registry.catalog_ok:
            st.caption("Model catalogue could not be retrieved; using the configured default.")

    with st.container(border=True):
        st.markdown(PRIVACY_NOTICE)
        ack = st.checkbox(ACK_LABEL, key="ack")
        access = ""
        if s.app_access_code:
            access = st.text_input("Access code", type="password", key="access")

    analyze = st.button("ANALYZE & GENERATE", type="primary")

    if analyze:
        run_analysis(ctx, {
            "job_mode": job_mode, "job_text": ss.get("job_text", ""), "job_url": ss.get("job_url", ""),
            "profile": ss.get("prof_text", ""), "li_url": ss.get("li_url", ""), "company": ss.get("company", ""),
            "title": ss.get("title_in", ""), "model": model_sel, "ack": ack, "access": access,
        })

    flash = ss.pop("flash", None)
    if flash:
        _show_message(*flash)
    if ss.get("report") is not None:
        render_results(ctx, model_sel)


if __name__ == "__main__":
    main()
