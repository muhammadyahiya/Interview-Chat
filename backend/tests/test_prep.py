"""Tests for the mock-interview prep features, using dummy data."""
from __future__ import annotations

from interview_chatbot.prep import (
    CHALLENGES,
    ProgressStore,
    build_quiz,
    detect_skills,
    grade_quiz,
    improvement,
    learning_plan,
    retest_skills,
    run_challenge,
)

DUMMY_RESUME = "Jane Roe. 5 years Python (FastAPI), PostgreSQL, Kafka microservices, some PyTorch."
CH = {c["id"]: c for c in CHALLENGES}


def _answers(quiz, correct_for):
    return {q["id"]: (q["answer"] if q["skill"] in correct_for else (q["answer"] + 1) % 4) for q in quiz}


def test_detect_skills_from_resume():
    assert set(detect_skills(DUMMY_RESUME)) == {"python", "sql", "system_design", "ml"}


def test_resume_persisted_per_user():
    ProgressStore("Alice").save_resume(DUMMY_RESUME)
    assert ProgressStore("alice").load_resume() == DUMMY_RESUME
    assert ProgressStore("bob").load_resume() == ""


def test_full_learning_cycle():
    store = ProgressStore("jane")
    # 1) diagnostic: strong in python, weak in sql & ml
    quiz = build_quiz(["python", "sql", "ml"], per_skill=4, seed=1)
    graded = grade_quiz(quiz, _answers(quiz, {"python"}))
    store.record_attempt("quiz", graded["results"], {"question_ids": [q["id"] for q in quiz]})
    assert store.weak_skills() == ["sql", "ml"] or set(store.weak_skills()) == {"sql", "ml"}

    # 2) learning plan: retest locked until all resources done
    plan = {p["skill"]: p for p in learning_plan(store)}
    assert set(plan) == {"sql", "ml"} and not retest_skills(store)
    for r in plan["sql"]["resources"]:
        store.set_completed(r["id"])
    assert retest_skills(store) == ["sql"]

    # 3) retest sql: prefers fresh questions; now answers correctly -> improvement
    again = build_quiz(["sql"], per_skill=4, seen=store.seen_question_ids(), seed=2)
    graded = grade_quiz(again, _answers(again, {"sql"}))
    store.record_attempt("quiz", graded["results"], {"question_ids": [q["id"] for q in again]})
    imp = improvement(store)["sql"]
    assert imp["first"] == 0 and imp["latest"] == 100 and imp["passed"] and imp["attempts"] == 2
    assert store.weak_skills() == ["ml"]


def test_custom_url_resource_validation():
    store = ProgressStore("jane")
    item = store.add_custom_resource("sql", "My blog", "https://example.com/sql")
    store.record_attempt("quiz", {"sql": (0, 4)})
    assert item["id"] in {r["id"] for r in learning_plan(store)[0]["resources"]}
    try:
        store.add_custom_resource("sql", "bad", "javascript:alert(1)")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_coding_correct_and_wrong():
    good = "def is_palindrome(s):\n    t=[c.lower() for c in s if c.isalnum()]\n    return t==t[::-1]\n"
    assert run_challenge(good, CH["c_palindrome"])["passed"] == 3
    res = run_challenge(CH["c_palindrome"]["starter"], CH["c_palindrome"])
    assert res["passed"] < res["total"]


def test_coding_error_timeout_and_isolation():
    assert "not defined" in run_challenge("x = 1", CH["c_palindrome"])["error"]
    loop = run_challenge("def is_palindrome(s):\n    while True: pass\n", CH["c_palindrome"])
    assert loop["passed"] == 0 and loop["error"]
    assert run_challenge("def is_palindrome(s:\n", CH["c_palindrome"])["error"]
    # prints must not break result parsing; env must be empty
    code = "import os\ndef is_palindrome(s):\n    print('hi')\n    return 'HOME' not in os.environ and 'PATH' not in os.environ\n"
    assert run_challenge(code, CH["c_palindrome"])["passed"] == 2  # True for 2 of 3 expected-True/False cases


def test_two_sum_solution_passes():
    code = "def two_sum(nums, target):\n    seen={}\n    for i,n in enumerate(nums):\n        if target-n in seen: return [seen[target-n], i]\n        seen[n]=i\n"
    assert run_challenge(code, CH["c_two_sum"])["passed"] == 3


def test_llm_provider_routing(monkeypatch):
    from interview_chatbot import config, llm

    captured = {}
    monkeypatch.setattr(llm, "LLM", lambda **kw: captured.update(kw) or kw)

    def build(model, **env):
        for k, v in {"LLM_MODEL": model, "LLM_BASE_URL": "", **env}.items():
            monkeypatch.setenv(k, v)
        config.get_settings.cache_clear()
        captured.clear()
        return llm.get_llm()

    kw = build("openrouter/openai/gpt-oss-20b:free", OPENROUTER_API_KEY="k1")
    assert kw["base_url"] == llm.OPENROUTER_BASE and kw["api_key"] == "k1"
    assert "HTTP-Referer" in kw["extra_headers"]
    kw = build("huggingface/org/model", HF_TOKEN="hf1")
    assert kw["model"] == "openai/org/model" and kw["base_url"] == llm.HF_BASE and kw["api_key"] == "hf1"
    assert llm.check_ollama_health()[0] is True
    monkeypatch.setenv("HF_TOKEN", "")
    config.get_settings.cache_clear()
    assert llm.check_ollama_health()[0] is False
