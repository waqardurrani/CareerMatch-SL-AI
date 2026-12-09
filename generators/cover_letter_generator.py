"""Assembles the full cover letter (header, date, salutation, closing) around model-written paragraphs."""
from __future__ import annotations

from datetime import date


def format_date(d: date | None = None) -> str:
    d = d or date.today()
    return f"{d.day} {d.strftime('%B %Y')}"


def build_letter_text(info: dict, company: str, job_title: str, subject_line: str,
                      paragraphs: list[str], today: date | None = None) -> str:
    name = info.get("name") or "[Your Name]"
    header = [name]
    for key in ("email", "phone", "linkedin"):
        if info.get(key):
            header.append(info[key])
    subject = subject_line.strip() or f"Application for {job_title}"
    if not subject.lower().startswith(("application", "re:", "subject")):
        subject = f"Application for {job_title}: {subject}"
    parts = ["\n".join(header), format_date(today), f"Hiring Manager\n{company}", f"Subject: {subject}",
             "Dear Hiring Manager,", *paragraphs, "Kind regards,\n" + name]
    return "\n\n".join(parts)


def split_letter(text: str) -> list[str]:
    return [p.strip() for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]
