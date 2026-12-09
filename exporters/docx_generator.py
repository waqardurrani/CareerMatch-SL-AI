"""Word (.docx) generation with python-docx: A4, Calibri 11, black on white, plain business style."""
from __future__ import annotations

import io

from docx import Document
from docx.enum.text import WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from generators.cover_letter_generator import split_letter
from generators.keyword_generator import SECTION_NOTES, SECTION_ORDER, ReportData, relevance_sentence

FONT = "Calibri"  # Aptos is not installed on most machines; Calibri is universally available.


def _new_doc() -> Document:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.54)
    sec.top_margin = sec.bottom_margin = Cm(2.54)
    for name in ("Normal", "List Bullet", "Heading 1", "Heading 2", "Title"):
        st = doc.styles[name]
        st.font.name = FONT
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT) if st.element.rPr is not None else None
    doc.styles["Normal"].font.size = Pt(11)
    doc.styles["List Bullet"].font.size = Pt(11)
    doc.styles["Normal"].paragraph_format.space_after = Pt(6)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.08
    doc.styles["Title"].font.size = Pt(18)
    doc.styles["Heading 1"].font.size = Pt(14)
    doc.styles["Heading 2"].font.size = Pt(12)
    for n in ("Heading 1", "Heading 2"):
        doc.styles[n].font.bold = True
        doc.styles[n].paragraph_format.space_before = Pt(12)
        doc.styles[n].paragraph_format.space_after = Pt(4)
    return doc


def _bytes(doc: Document) -> bytes:
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _labelled(doc: Document, label: str, value: str, style: str | None = None) -> None:
    p = doc.add_paragraph(style=style)
    p.paragraph_format.space_after = Pt(2)
    p.add_run(f"{label}: ").bold = True
    p.add_run(value)


def _add_recommendations(doc: Document, data: ReportData) -> None:
    p = doc.add_paragraph()
    p.add_run("Position: ").bold = True
    p.add_run(data.job_title)
    p.add_run("    Company: ").bold = True
    p.add_run(data.company)
    doc.add_paragraph(relevance_sentence(data.relevance))
    for key, title in SECTION_ORDER:
        items = data.groups.get(key, [])
        if not items:
            continue
        doc.add_heading(title, level=2)
        if key in SECTION_NOTES:
            doc.add_paragraph(SECTION_NOTES[key]).runs[0].italic = True
        for r in items:
            bp = doc.add_paragraph(style="List Bullet")
            bp.paragraph_format.space_after = Pt(2)
            bp.add_run(r.keyword).bold = True
            bp.add_run(f"  ({r.priority} priority)")
            for label, val in (("CV evidence", r.evidence), ("Why it matters", r.reason),
                               ("Suggested section", r.cv_section), ("Suggested wording", r.suggested_wording)):
                if val:
                    sub = doc.add_paragraph()
                    sub.paragraph_format.left_indent = Cm(1.2)
                    sub.paragraph_format.space_after = Pt(1)
                    sub.add_run(f"{label}: ").italic = True
                    sub.add_run(val)


def _add_letter(doc: Document, letter_text: str) -> None:
    blocks = split_letter(letter_text)
    for i, block in enumerate(blocks):
        lines = block.split("\n")
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(10 if i else 12)
        for j, line in enumerate(lines):
            run = p.add_run(line)
            if line.startswith("Subject:"):
                run.bold = True
            if j < len(lines) - 1:
                run.add_break()


def build_keywords_docx(data: ReportData) -> bytes:
    doc = _new_doc()
    doc.add_heading("CV Keywords and Skills Recommendations", level=1)
    _add_recommendations(doc, data)
    return _bytes(doc)


def build_cover_letter_docx(letter_text: str) -> bytes:
    doc = _new_doc()
    _add_letter(doc, letter_text)
    return _bytes(doc)


def build_report_docx(data: ReportData, letter_text: str) -> bytes:
    doc = _new_doc()
    doc.add_paragraph("CareerMatch AI - Application Report", style="Title")
    doc.add_paragraph(f"{data.job_title} at {data.company}")
    doc.add_heading("1. CV Keywords and Skills Recommendations", level=1)
    _add_recommendations(doc, data)
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    doc.add_heading("2. Cover Letter", level=1)
    _add_letter(doc, letter_text)
    return _bytes(doc)
