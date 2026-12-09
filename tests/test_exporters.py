import io

from docx import Document

from exporters import docx_generator as dg
from generators import keyword_generator as kg
from generators.cover_letter_generator import build_letter_text
from tests.sample_data import SAMPLES


def _data(engine):
    job, cv = SAMPLES["engineering"]
    b = engine.analyse(job, cv, "Acme Ltd", "", "m")
    out = engine.generate(b, "m")
    rep = kg.ReportData(b.job_title, "Acme Ltd", b.relevance, kg.group(out.result.recommendations), "m", True)
    letter = build_letter_text(b.cv_info, "Acme Ltd", b.job_title, out.result.cover_letter.subject_line, out.result.cover_letter.paragraphs)
    return rep, letter


def _open(data: bytes) -> Document:
    assert data[:2] == b"PK"  # valid zip container
    return Document(io.BytesIO(data))


def test_all_three_documents_open_and_follow_format(engine):
    rep, letter = _data(engine)
    for blob in (dg.build_keywords_docx(rep), dg.build_cover_letter_docx(letter), dg.build_report_docx(rep, letter)):
        doc = _open(blob)
        sec = doc.sections[0]
        assert round(sec.page_width.cm, 1) == 21.0 and round(sec.page_height.cm, 1) == 29.7
        assert doc.styles["Normal"].font.name == "Calibri" and doc.styles["Normal"].font.size.pt == 11


def test_content_present(engine):
    rep, letter = _data(engine)
    kw = "\n".join(p.text for p in _open(dg.build_keywords_docx(rep)).paragraphs)
    assert "Potential skill gaps" in kw and "etap" in kw.lower() and "not a probability" in kw
    cl = "\n".join(p.text for p in _open(dg.build_cover_letter_docx(letter)).paragraphs)
    assert "Dear Hiring Manager" in cl and "Acme Ltd" in cl
    full = "\n".join(p.text for p in _open(dg.build_report_docx(rep, letter)).paragraphs)
    assert "Cover Letter" in full and "Recommendations" in full


def test_edited_letter_is_exported(engine):
    rep, _ = _data(engine)
    doc = _open(dg.build_cover_letter_docx("Hello\n\nMy EDITED paragraph."))
    assert "EDITED" in "\n".join(p.text for p in doc.paragraphs)


def test_special_characters_and_bullets(engine):
    rep, _ = _data(engine)
    rep.groups["gap"][0].reason = "Ünïcode & <tags> \u2013 ok"
    doc = _open(dg.build_keywords_docx(rep))
    assert any(p.style.name == "List Bullet" for p in doc.paragraphs)
