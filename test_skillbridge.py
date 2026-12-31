"""Tests for SkillBridge AI core logic. Run: python3 -m pytest test_skillbridge.py
(or plain: python3 test_skillbridge.py)"""
from skillbridge import (SAMPLE_JD, SAMPLE_RESUME, analyse, build_report,
                         extract_skills, interview_questions, section_scores,
                         study_plan, tfidf_cosine)


def test_extract_skills_aliases():
    found = extract_skills("I know Python, sklearn, React.js and ML models")
    assert "Python" in found and "Scikit-learn" in found and "React" in found


def test_extract_skills_no_false_java_in_javascript():
    found = extract_skills("JavaScript developer")
    assert "JavaScript" in found and "Java" not in found


def test_tfidf_identical_is_one():
    assert tfidf_cosine("python machine learning", "python machine learning") > 0.99


def test_tfidf_unrelated_is_low():
    assert tfidf_cosine("python machine learning models",
                        "cooking recipes kitchen garden") < 0.2


def test_tfidf_empty():
    assert tfidf_cosine("", "python") == 0.0


def test_sample_analysis_numbers():
    r = analyse(SAMPLE_RESUME, SAMPLE_JD)
    assert 0 <= r["readiness"] <= 100
    assert "Python" in r["matched"] and "Machine Learning" in r["matched"]
    assert "Docker" in r["missing"]  # JD asks, sample resume lacks it
    assert r["similarity"] > 0.1
    assert len(r["plan"]) == 14
    assert r["questions"]
    # formula must explain the score
    assert str(r["readiness"]) in r["formula"]


def test_perfect_match_scores_high():
    r = analyse(SAMPLE_JD, SAMPLE_JD)
    assert r["skill_score"] == 100.0
    assert r["missing"] == []
    assert r["readiness"] >= 80


def test_empty_resume_scores_low():
    r = analyse("hello world", SAMPLE_JD)
    assert r["readiness"] < 35
    assert r["matched"] == []


def test_weighted_gap_order():
    r = analyse("Python developer", "Python Python Python Docker Docker AWS")
    # Docker mentioned twice + cloud weight -> before AWS
    assert r["missing"].index("Docker") < r["missing"].index("AWS")


def test_section_scores():
    s = section_scores(SAMPLE_RESUME)
    assert s["Projects"] >= 50 and s["Education"] >= 50
    assert section_scores("nothing here")["Projects"] == 0


def test_study_plan_shape():
    plan = study_plan(["Docker", "SQL"], ["Python"])
    assert len(plan) == 14 and plan[0]["focus"] == "Docker"
    assert "mock" in plan[-1]["focus"].lower()


def test_questions_gap_first():
    qs = interview_questions(["Docker"], ["Python"])
    assert qs[0]["skill"] == "Docker" and "Gap" in qs[0]["type"]


def test_report_contains_score_and_plan():
    r = analyse(SAMPLE_RESUME, SAMPLE_JD)
    report = build_report(r, "AI/ML Intern")
    assert f"{r['readiness']}/100" in report and "Day 14" in report


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\n{len(tests)}/{len(tests)} tests passed")
    r = analyse(SAMPLE_RESUME, SAMPLE_JD)
    print("\nSample demo numbers:")
    print(" readiness:", r["readiness"], "| verdict:", r["verdict"])
    print(" skill_score:", r["skill_score"], "| tfidf cosine:", r["similarity"],
          "| similarity_score:", r["similarity_score"],
          "| section_score:", r["section_score"])
    print(" matched:", ", ".join(r["matched"]))
    print(" missing:", ", ".join(r["missing"]))
    print(" categories:", r["category_scores"])
