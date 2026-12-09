import pytest

from core.cv_parser import extract_email, extract_name, extract_phone, parse_cv
from core.job_parser import extract_job_title, parse_job
from security.input_validation import ValidationError, sanitize_text, validate_length
from tests.sample_data import SAMPLES


def test_job_requirements_sections_extracted():
    pj = parse_job(SAMPLES["engineering"][0])
    assert any("ETAP" in r for r in pj.sections["requirements"])
    assert any("PMP" in r for r in pj.sections["preferred"])
    assert any("commissioning" in r for r in pj.sections["responsibilities"])


def test_cv_extraction():
    cv = parse_cv(SAMPLES["engineering"][1])
    assert cv.name == "Amira Hassan"
    assert cv.email == "amira.hassan@example.com"
    assert cv.phone and "300" in cv.phone
    assert any("grid station" in u for u in cv.sections["experience"])


@pytest.mark.parametrize("key,expected", [
    ("engineering", "Senior Electrical Engineer"), ("project_management", "Project Manager"),
    ("software", "Software Developer"), ("finance", "Finance Officer"),
    ("procurement", "Procurement Specialist"), ("graduate", "Graduate Engineer Trainee"),
    ("experienced", "Operations Director"),
])
def test_job_title_identified_for_all_samples(key, expected):
    title, source = extract_job_title(SAMPLES[key][0])
    assert title and title.startswith(expected.split(" - ")[0]) and source != "none"


def test_label_title():
    assert extract_job_title("About us\nJob Title: Site Engineer (Remote)\nDetails")[0] == "Site Engineer"


def test_missing_job_title_returns_none():
    assert extract_job_title("We offer a friendly culture and great benefits.\nApply now by email.") == (None, "none")


def test_name_not_taken_from_heading():
    assert extract_name("Curriculum Vitae\nJohn Smith\njohn@example.com") == "John Smith"


def test_email_phone_helpers():
    assert extract_email("write to a.b+c@sub.example.org now") == "a.b+c@sub.example.org"
    assert extract_phone("Call +44 20 7946 0958 today") is not None
    assert extract_phone("Worked 2019-2023") is None


def test_sanitize_and_length_limits():
    assert sanitize_text("a\x00b\r\nc") == "ab\nc"
    with pytest.raises(ValidationError):
        validate_length("x" * 101, 100, "Text")
    with pytest.raises(ValidationError):
        validate_length("", 100, "Text")
