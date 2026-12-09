import json

from core.skill_extractor import SkillIndex, extract_job_skills
from core.skill_matcher import SkillMatcher, relevance_score
from core.text_cleaner import contains_term
from tests.sample_data import SAMPLES

CV = SAMPLES["engineering"][1]


def test_exact_match_with_evidence():
    m = SkillMatcher().match("etap", CV)
    assert m.exact and "ETAP" in m.evidence


def test_synonym_match_substation_grid_station():
    m = SkillMatcher().match("substation", "Designed 132kV grid station layouts for a utility")
    assert m.synonym and m.synonym_term == "grid station" and "grid station" in m.evidence.lower()


def test_fuzzy_is_only_a_hint_not_a_match():
    m = SkillMatcher().match("stakeholder managment", "Held regular stakeholder management meetings with clients")
    assert not m.exact and not m.synonym
    assert m.status == "fuzzy_hint" and m.fuzzy_score >= 88


def test_gap_has_no_match_or_evidence():
    m = SkillMatcher().match("pmp", CV)
    assert m.status == "none" and m.evidence == ""


def test_short_terms_do_not_match_ordinary_words():
    assert not contains_term("The team sat down and ate fat free food", "sat")
    assert contains_term("Completed SAT at site", "sat")


def test_extract_job_skills_importance():
    skills = {s.skill: s.importance for s in extract_job_skills(SAMPLES["engineering"][0])}
    assert skills["etap"] == "mandatory" and skills["pmp"] == "preferred"


def test_dictionary_extendable_via_json(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps({"categories": {"Custom": {"widget welding": ["arc welding"]}}}))
    idx = SkillIndex.from_file(p)
    m = SkillMatcher(idx).match("widget welding", "Certified in arc welding for 4 years")
    assert m.synonym


def test_relevance_weights_and_bounds(settings):
    entries = [{"importance": "mandatory", "exact": True, "synonym": True, "context": 1.0},
               {"importance": "mandatory", "exact": False, "synonym": False, "context": 0.0}]
    r = relevance_score(entries, settings.normalised_weights)
    assert r["score"] == 50 and r["exact"] == 50
    assert relevance_score([], (0.4, 0.25, 0.35))["score"] == 0
    from config import Settings
    assert abs(sum(Settings(weight_exact=2, weight_synonym=1, weight_context=1).normalised_weights) - 1) < 1e-9
