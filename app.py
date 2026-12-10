"""CareerMatch AI - Streamlit application (Render-ready).

Run locally:  streamlit run app.py        Render start command is in render.yaml / README.
"""
from __future__ import annotations

import html
import json
import logging

import streamlit as st
import streamlit.components.v1 as components

from config import load_settings
from core.pipeline import (
    JOB_PASTE, JOB_URL, PROF_CV, PROF_LI, AppContext, FormInput, UserFacingError, regenerate_letter, run_full,
)
from exporters import docx_generator as docx
from generators import keyword_generator as kg
from providers.model_registry import AUTO_VALUE
from providers.provider_pool import ProviderPool
from security.privacy import ACK_LABEL, PRIVACY_NOTICE

TAGLINE = "Your experience. Their requirements. A better application."
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

st.set_page_config(page_title="CareerMatch AI", page_icon="\U0001F3AF", layout="centered")

CSS = """
<style>
.block-container {max-width: 860px; padding-top: 2rem;}
.cm-hero h1 {color:#0f1f3d; font-size:2.2rem; margin:0; letter-spacing:-.02em;}
.cm-hero p {color:#475569; margin:.2rem 0 1rem 0; font-size:1.05rem;}
.cm-warn {background:#fffbeb; border:1px solid #fde68a; color:#92400e; border-radius:12px; padding:10px 14px; margin:8px 0;}
.cm-score {background:#fff; border:1px solid #dbeafe; border-left:5px solid #2563eb; border-radius:12px; padding:12px 16px; margin-bottom:10px; color:#0f1f3d;}
.cm-score span {display:block; color:#64748b; font-size:.85rem; margin-top:2px;}
.cm-sec {background:#fff; border:1px solid #e2e8f0; border-radius:14px; padding:12px 16px; margin:12px 0;}
.cm-sec h3 {color:#0f1f3d; margin:0 0 6px 0; font-size:1.02rem;} .cm-sec h3 small {color:#64748b; font-weight:500; margin-left:6px;}
.cm-matched_high {border-left:5px solid #16a34a;} .cm-matched_other {border-left:5px solid #86efac;}
.cm-underrepresented {border-left:5px solid #f59e0b;} .cm-recommended_keyword {border-left:5px solid #2563eb;}
.cm-gap {border-left:5px solid #dc2626;} .cm-improvement {border-left:5px solid #64748b;}
.cm-note {color:#92400e; font-size:.85rem; margin:0 0 6px 0;} .cm-empty {color:#94a3b8; font-size:.9rem; margin:0;}
.cm-item {border-top:1px solid #f1f5f9; padding:8px 0; color:#1e293b;} .cm-head {display:flex; gap:8px; align-items:center;}
.cm-row {font-size:.9rem; color:#334155; margin-top:3px;} .cm-row span {color:#64748b; font-weight:600; margin-right:6px;}
.cm-badge {font-size:.72rem; padding:2px 8px; border-radius:999px; font-weight:600;}
.cm-high {background:#dcfce7; color:#166534;} .cm-med {background:#fef3c7; color:#92400e;} .cm-low {background:#e2e8f0; color:#475569;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius:16px;}
@media (max-width: 640px) {.cm-hero h1 {font-size:1.6rem;}}
</style>
"""

DEFAULTS = {"job_mode": JOB_PASTE, "job_text": "", "job_url": "", "profile_mode": PROF_CV, "profile_text": "",
            "linkedin_url": "", "company": "", "title": "", "model_sel": AUTO_VALUE, "ack": False, "access": ""}


@st.cache_resource(show_spinner=False)
def get_ctx() -> AppContext:
    cfg = load_settings()
    logging.basicConfig(level=cfg.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return AppContext(cfg)


def md_safe(text: str) -> str:
    """Escape '$' so Streamlit does not render user text as LaTeX."""
    return text.replace("$", "\\$")


def client_id() -> str:
    try:
        ip = st.context.ip_address
        if ip:
            return ip
    except Exception:  # noqa: BLE001
        pass
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        c = get_script_run_ctx()
        return f"session:{c.session_id}" if c else "local"
    except Exception:  # noqa: BLE001
        return "local"


def _js_string(text: str) -> str:
    """JSON string literal that is inert inside a <script>: no '<', '>' or '&' ever appear in the output,
    so user/LLM text can never close the tag or open a comment. Non-ASCII is \\u-escaped by json.dumps."""
    return json.dumps(text).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def copy_button(label: str, text: str) -> None:
    """Clipboard button (Streamlit has none built in). Falls back to execCommand if the Clipboard API is blocked."""
    page = (
        '<button id="b" style="font:600 14px system-ui;padding:8px 16px;border:1px solid #cbd5e1;border-radius:10px;'
        'background:#fff;color:#0f1f3d;cursor:pointer">' + html.escape(label) + "</button><script>"
        "const t=" + _js_string(text) + ";const b=document.getElementById('b');const l=b.textContent;"
        "b.onclick=async()=>{try{await navigator.clipboard.writeText(t)}catch(e){const a=document.createElement('textarea');"
        "a.value=t;document.body.appendChild(a);a.select();document.execCommand('copy');a.remove()}"
        "b.textContent='Copied \\u2713';setTimeout(()=>b.textContent=l,1800)};</script>"
    )
    if hasattr(st, "iframe"):  # components.v1.html is deprecated in recent Streamlit
        st.iframe(page, height=46)
    else:  # pragma: no cover - older Streamlit
        components.html(page, height=46)


def main() -> None:
    ctx = get_ctx()
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f'<div class="cm-hero"><h1>CareerMatch AI</h1><p>{TAGLINE}</p></div>', unsafe_allow_html=True)

    # Keep every input alive across reruns (Streamlit drops state of widgets that are not rendered).
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
        st.session_state[k] = st.session_state[k]
    if "pending_letter" in st.session_state:  # set by Regenerate before the text area is created
        st.session_state["letter_text"] = st.session_state.pop("pending_letter")

    status = ctx.provider.get_provider_status()
    if status.mode == "mock":
        st.info("Mock mode is active: no AI provider key is configured, so results come from simple offline rules. "
                "Set OPENROUTER_API_KEY, GROQ_API_KEY and/or GEMINI_API_KEY for real AI output.")
    elif not status.available:
        st.error(f"AI model service unavailable: {status.message}")

    with st.container(border=True):
        st.subheader("1 \u00b7 Job advertisement")
        st.radio("Job source", [JOB_PASTE, JOB_URL], key="job_mode", horizontal=True, label_visibility="collapsed")
        if st.session_state["job_mode"] == JOB_PASTE:
            st.text_area("Job description", key="job_text", height=260, placeholder="Paste the full job advertisement here...")
        else:
            st.text_input("Job advertisement URL", key="job_url", placeholder="https://company.com/careers/job-123",
                          help="Public pages only. LinkedIn job pages are never fetched automatically; paste the text instead.")

    with st.container(border=True):
        st.subheader("2 \u00b7 Professional profile")
        st.radio("Profile source", [PROF_CV, PROF_LI], key="profile_mode", horizontal=True, label_visibility="collapsed")
        label = "CV text" if st.session_state["profile_mode"] == PROF_CV else "LinkedIn profile text"
        st.text_area(label, key="profile_text", height=260,
                     placeholder="Paste your CV here..." if st.session_state["profile_mode"] == PROF_CV
                     else "Paste your LinkedIn About, Experience and Skills text here...")
        st.text_input("LinkedIn profile URL (optional, reference only)", key="linkedin_url",
                      placeholder="https://www.linkedin.com/in/your-name",
                      help="Shown on your letter only. It is never visited; paste your profile text above.")

    with st.container(border=True):
        st.subheader("3 \u00b7 Application details")
        c1, c2 = st.columns(2)
        c1.text_input("Company name *", key="company", placeholder="e.g. Northwind Energy")
        c2.text_input("Job title (optional)", key="title", help="Used only if the title cannot be found in the advertisement.")

    with st.container(border=True):
        st.subheader("4 \u00b7 AI model")
        choices = ctx.choices()
        labels = {v: l for l, v in choices}
        if st.session_state["model_sel"] not in labels:
            st.session_state["model_sel"] = AUTO_VALUE
        st.selectbox("Model", [v for _, v in choices], key="model_sel", format_func=lambda v: labels.get(v, v),
                     help="Only free models and free-tier providers are used. There is no paid fallback.")
        st.caption(f"Selected: **{md_safe(ctx.registry.describe(st.session_state['model_sel']) if st.session_state['model_sel'] != '__mock__' else 'Mock provider')}**")
        if not ctx.registry.catalog_ok:
            st.caption("Model catalogue could not be retrieved; using the configured defaults.")

    with st.container(border=True):
        st.markdown(PRIVACY_NOTICE)
        st.checkbox(ACK_LABEL, key="ack")
        if ctx.s.app_access_code:
            st.text_input("Access code", key="access", type="password")

    analyze = st.button("ANALYZE & GENERATE", type="primary", use_container_width=True)

    if analyze:
        st.session_state.pop("result", None)
        ss = st.session_state
        form = FormInput(ss["job_mode"], ss["job_text"], ss["job_url"], ss["profile_mode"], ss["profile_text"],
                         ss["linkedin_url"], ss["company"], ss["title"], ss["model_sel"], ss["ack"], ss["access"])
        box = st.status("Starting analysis...", expanded=True)
        try:
            result = run_full(ctx, form, client_id(), progress=lambda m: box.write(m))
            box.update(label="Analysis complete", state="complete", expanded=False)
            st.session_state["result"] = result
            st.session_state["letter_text"] = result.letter_text
        except UserFacingError as e:
            box.update(label="Could not complete the analysis", state="error", expanded=False)
            (st.warning if e.kind == "warning" else st.error)(md_safe(e.message))

    res = st.session_state.get("result")
    if res:
        used = "; ".join(dict.fromkeys(res.models_used)) or res.label
        st.success(md_safe(f"Position identified: {res.bundle.job_title}. Generated with: {used}."))
        for w in res.warnings:
            st.warning(md_safe(w))
        tab1, tab2 = st.tabs(["CV Keywords & Skills", "Cover Letter"])
        with tab1:
            st.markdown(kg.to_html(res.report), unsafe_allow_html=True)
            plain = kg.to_plain_text(res.report)
            copy_button("Copy Recommendations", plain)
            with st.expander("Plain-text version"):
                st.code(plain, language=None, wrap_lines=True)
            st.download_button("Download Keywords & Skills (.DOCX)", docx.build_keywords_docx(res.report),
                               "CareerMatch_Keywords_and_Skills.docx", DOCX_MIME, key="dl_kw", on_click="ignore")
        with tab2:
            st.text_area("Cover letter (editable)", key="letter_text", height=520)
            st.caption("After editing, click outside the box (or press Ctrl+Enter) so copy and download use your changes.")
            letter = st.session_state["letter_text"]
            copy_button("Copy Cover Letter", letter)
            b1, b2 = st.columns(2)
            if b1.button("Regenerate Cover Letter", key="regen", use_container_width=True):
                try:
                    with st.spinner("Writing a new draft (one AI request, analysis reused)..."):
                        new_text, warns, models = regenerate_letter(ctx, res.bundle, st.session_state["model_sel"], client_id())
                    st.session_state["pending_letter"] = new_text
                    res.warnings = [w for w in res.warnings if not w.startswith("The cover letter")] + warns
                    res.models_used = res.models_used + models
                    st.rerun()
                except UserFacingError as e:
                    st.error(md_safe(e.message))
            b2.download_button("Download Cover Letter (.DOCX)", docx.build_cover_letter_docx(letter),
                               "CareerMatch_Cover_Letter.docx", DOCX_MIME, key="dl_letter", on_click="ignore",
                               use_container_width=True)
        st.download_button("Download Complete Report (.DOCX)", docx.build_report_docx(res.report, st.session_state["letter_text"]),
                           "CareerMatch_Complete_Report.docx", DOCX_MIME, key="dl_all", on_click="ignore")

    with st.expander("Provider status"):
        st.caption(status.message)
        if isinstance(ctx.provider, ProviderPool):
            snap = ctx.provider.quota_snapshot()
            if snap:
                st.table({"scope": list(snap), "seconds until available": list(snap.values())})
            else:
                st.caption("No requests have been routed yet. Providers are tried in random order among those with free quota left.")


main()
