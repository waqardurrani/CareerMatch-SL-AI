"""Groups recommendations and renders them as plain text (copy/Word) and safe HTML (screen)."""
from __future__ import annotations

import html
from dataclasses import dataclass

from core.output_validator import Recommendation

SECTION_ORDER = [
    ("matched_high", "High-priority matched skills"),
    ("matched_other", "Other matched skills"),
    ("underrepresented", "Underrepresented skills"),
    ("recommended_keyword", "Recommended keywords"),
    ("gap", "Potential skill gaps"),
    ("improvement", "Suggested CV improvements"),
]
SECTION_NOTES = {
    "gap": "Not demonstrated in your CV. Do NOT add these unless you genuinely have the experience.",
    "recommended_keyword": "Add only where it accurately describes work you have already done.",
}
_PRI = {"High": 0, "Medium": 1, "Low": 2}


@dataclass
class ReportData:
    job_title: str
    company: str
    relevance: dict
    groups: dict[str, list[Recommendation]]
    model_label: str = ""
    mock: bool = False


def group(recs: list[Recommendation]) -> dict[str, list[Recommendation]]:
    g: dict[str, list[Recommendation]] = {k: [] for k, _ in SECTION_ORDER}
    for r in sorted(recs, key=lambda r: (_PRI[r.priority], r.keyword)):
        if r.classification == "matched":
            g["matched_high" if r.priority == "High" else "matched_other"].append(r)
        else:
            g[r.classification].append(r)
    return g


def relevance_sentence(rel: dict) -> str:
    return (f"Relevance indicator: {rel.get('score', 0)}/100 (exact {rel.get('exact', 0)}%, related terms {rel.get('synonym', 0)}%, "
            f"contextual {rel.get('context', 0)}%). This is a guide to keyword alignment only, not a probability of being shortlisted.")


def to_plain_text(d: ReportData) -> str:
    out = [f"CV KEYWORDS & SKILLS RECOMMENDATIONS", f"Position: {d.job_title}", f"Company: {d.company}", relevance_sentence(d.relevance), ""]
    for key, title in SECTION_ORDER:
        items = d.groups.get(key, [])
        if not items:
            continue
        out.append(title.upper())
        if key in SECTION_NOTES:
            out.append(SECTION_NOTES[key])
        for r in items:
            out.append(f"- {r.keyword} [{r.priority} priority]")
            for label, val in (("CV evidence", r.evidence), ("Why it matters", r.reason),
                               ("Suggested section", r.cv_section), ("Suggested wording", r.suggested_wording)):
                if val:
                    out.append(f"    {label}: {val}")
        out.append("")
    return "\n".join(out).strip()


def _safe(v: str) -> str:
    """Escape for embedding in st.markdown HTML: one line (no blank lines) and no '$' (LaTeX trigger)."""
    return html.escape(" ".join(str(v).split())).replace("$", "&#36;")


def to_html(d: ReportData) -> str:
    e = _safe
    badge = {"High": "cm-high", "Medium": "cm-med", "Low": "cm-low"}
    parts = [f'<div class="cm-score"><strong>{d.relevance.get("score", 0)}/100</strong> relevance indicator'
             f'<span>{e(relevance_sentence(d.relevance).split("/100 ", 1)[1])}</span></div>']
    if d.mock:
        parts.append('<div class="cm-warn">Mock mode: these results come from simple offline rules, not an AI model.</div>')
    for key, title in SECTION_ORDER:
        items = d.groups.get(key, [])
        parts.append(f'<section class="cm-sec cm-{key}"><h3>{e(title)} <small>{len(items)}</small></h3>')
        if key in SECTION_NOTES and items:
            parts.append(f'<p class="cm-note">{e(SECTION_NOTES[key])}</p>')
        if not items:
            parts.append('<p class="cm-empty">Nothing in this category.</p>')
        for r in items:
            parts.append(f'<div class="cm-item"><div class="cm-head"><b>{e(r.keyword)}</b>'
                         f'<span class="cm-badge {badge[r.priority]}">{r.priority}</span></div>')
            for label, val in (("CV evidence", r.evidence), ("Why it matters", r.reason),
                               ("Suggested section", r.cv_section), ("Suggested wording", r.suggested_wording)):
                if val:
                    parts.append(f'<div class="cm-row"><span>{label}</span>{e(val)}</div>')
            parts.append("</div>")
        parts.append("</section>")
    return "".join(parts)
