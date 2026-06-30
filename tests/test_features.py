"""Tests for memory, coding, topics, difficulty, learning path, resume persistence, and speech (no live LLM)."""
from interview_chatbot_lg.memory import (
    SessionMemory, extract_score, get_history_store,
    save_resume, load_resume, save_asked_questions, load_asked_questions,
)
from interview_chatbot_lg.service import (
    DIFFICULTY_LEVELS, INTERVIEW_TYPES, _phase_distribution,
    _parse_numbered_questions, _parse_phased_output,
)
from interview_chatbot_lg.tools.coding import parse_problems, run_python


# ----- score extraction -----
def test_extract_score():
    assert extract_score("**Score**: 7/10") == 7.0
    assert extract_score("Score: 9.5/10 great") == 9.5
    assert extract_score("no score here") is None
    assert extract_score("Score: 20/10") == 10.0  # clamped


# ----- session (short-term) memory -----
def test_session_memory_transcript():
    m = SessionMemory()
    m.add("interview", "Generated prep for Python")
    m.add("coding", "Solved two-sum")
    t = m.transcript()
    assert "Python" in t and "two-sum" in t
    m.clear()
    assert m.transcript() == ""


# ----- long-term history store -----
def test_history_store_records_and_aggregates():
    store = get_history_store("tester")
    store.add_event("mock", topic="Python", score=8.0, summary="mock 1")
    store.add_event("coding", topic="Python", score=6.0, summary="coding 1")
    store.add_event("research", topic="DevOps", summary="researched k8s")

    events = store.events()
    assert len(events) == 3

    m = store.metrics()
    assert m["total_activities"] == 3
    assert m["avg_score"] == 7.0  # (8 + 6) / 2
    assert m["best_score"] == 8.0
    assert m["counts_by_topic"]["Python"] == 2
    assert len(m["timeline"]) == 2  # only scored events


def test_history_store_filter_by_kind():
    store = get_history_store("tester2")
    store.add_event("mock", score=5.0)
    store.add_event("coding", score=7.0)
    assert len(store.events(kind="coding")) == 1


# ----- coding: problem parsing -----
def test_parse_problems_multiple():
    md = (
        "### Problem 1: Reverse a string\nReturn the reversed string.\n\n"
        "### Problem 2: FizzBuzz\nPrint 1..n with FizzBuzz rules."
    )
    problems = parse_problems(md)
    assert len(problems) == 2
    assert problems[0].title == "Reverse a string"
    assert "reversed" in problems[0].statement


def test_parse_problems_fallback_single():
    problems = parse_problems("Just solve two-sum.")
    assert len(problems) == 1


# ----- coding: python execution sandbox -----
def test_run_python_success():
    res = run_python("print(2 + 2)")
    assert res.ran and res.exit_code == 0
    assert "4" in res.stdout


def test_run_python_error():
    res = run_python("raise ValueError('boom')")
    assert res.ran and res.exit_code != 0
    assert "ValueError" in res.stderr


def test_run_python_timeout():
    res = run_python("while True: pass", timeout=2)
    assert res.timed_out is True


# ----- extended profile -----
def test_profile_onboarding_fields():
    from interview_chatbot_lg.auth import get_user_store

    store = get_user_store()
    store.register("zoe", "pw1234")
    p = store.update_profile(
        "zoe", experience_level="Senior (5-10 yrs)",
        preferred_language="Python", interests=["AI Engineering", "DevOps Engineer"],
        profile_complete=True,
    )
    assert p.profile_complete is True
    assert p.preferred_language == "Python"
    assert "AI Engineering" in p.interests


# ----- topics -----
def test_topics_module():
    from interview_chatbot_lg.topics import CODING_LANGUAGES, PRESET_TOPICS

    assert "Python" in CODING_LANGUAGES
    assert CODING_LANGUAGES["C++"] == "c_cpp"
    assert any("AI" in t for t in PRESET_TOPICS)


# ----- speech (STT/TTS) -----
def test_synthesize_empty_returns_none():
    from interview_chatbot_lg import speech

    assert speech.synthesize("") is None
    assert speech.synthesize("   ") is None


def test_transcribe_empty_returns_empty():
    from interview_chatbot_lg import speech

    assert speech.transcribe(b"") == ""


def test_transcribe_backend_dispatch(monkeypatch):
    """Falls through to the next backend when one returns None; trims result."""
    from interview_chatbot_lg import speech

    monkeypatch.setattr(speech, "_transcribe_whisper", lambda b: None)  # offline unavailable
    monkeypatch.setattr(speech, "_transcribe_google", lambda b: "  hello there  ")
    assert speech.transcribe(b"RIFFfake") == "hello there"


def test_transcribe_all_backends_fail(monkeypatch):
    from interview_chatbot_lg import speech

    monkeypatch.setattr(speech, "_transcribe_whisper", lambda b: None)
    monkeypatch.setattr(speech, "_transcribe_google", lambda b: None)
    assert speech.transcribe(b"RIFFfake") == ""


def test_synthesize_prefers_edge_tts(monkeypatch):
    from interview_chatbot_lg import speech

    monkeypatch.setattr(speech, "_tts_edge", lambda t: (b"mp3audio", "audio/mpeg"))
    monkeypatch.setattr(speech, "_tts_macos", lambda t: None)
    monkeypatch.setattr(speech, "_tts_gtts", lambda t: None)
    out = speech.synthesize("read this")
    assert out == (b"mp3audio", "audio/mpeg")


def test_synthesize_falls_through_backends(monkeypatch):
    from interview_chatbot_lg import speech

    monkeypatch.setattr(speech, "_tts_edge", lambda t: None)
    monkeypatch.setattr(speech, "_tts_macos", lambda t: None)
    monkeypatch.setattr(speech, "_tts_gtts", lambda t: (b"ID3audio", "audio/mpeg"))
    out = speech.synthesize("read this")
    assert out == (b"ID3audio", "audio/mpeg")


# ----- difficulty levels -----
def test_difficulty_levels_config():
    assert DIFFICULTY_LEVELS["Low"]["total"] == 10
    assert DIFFICULTY_LEVELS["Medium"]["total"] == 15
    assert DIFFICULTY_LEVELS["High"]["total"] == 20
    assert DIFFICULTY_LEVELS["Low"]["coding"] == 2
    assert DIFFICULTY_LEVELS["High"]["coding"] == 4
    assert DIFFICULTY_LEVELS["Low"]["difficulty"] == "easy"
    assert DIFFICULTY_LEVELS["High"]["difficulty"] == "hard"


def test_phase_distribution_counts():
    for level in ("Low", "Medium", "High"):
        phases = _phase_distribution(level)
        interview_qs = sum(count for _, _, count in phases)
        cfg = DIFFICULTY_LEVELS[level]
        expected_interview = cfg["total"] - cfg["coding"]
        assert interview_qs == expected_interview, f"{level}: {interview_qs} != {expected_interview}"


def test_interview_types_defined():
    assert "Full Interview" in INTERVIEW_TYPES
    assert "HR / Behavioural" in INTERVIEW_TYPES
    assert "Technical" in INTERVIEW_TYPES
    assert "Coding Only" in INTERVIEW_TYPES


def test_phase_distribution_hr_only():
    phases = _phase_distribution("Medium", interview_type="hr")
    labels = {label for label, _, _ in phases}
    assert "Technical" not in labels
    assert "Behavioural" in labels
    assert "Introduction" in labels
    total = sum(count for _, _, count in phases)
    assert total == DIFFICULTY_LEVELS["Medium"]["total"]


def test_phase_distribution_technical_only():
    phases = _phase_distribution("Medium", interview_type="technical")
    labels = {label for label, _, _ in phases}
    assert "Behavioural" not in labels
    assert "Technical" in labels
    cfg = DIFFICULTY_LEVELS["Medium"]
    total = sum(count for _, _, count in phases)
    assert total == cfg["total"] - cfg["coding"]


def test_phase_distribution_coding_only():
    phases = _phase_distribution("Medium", interview_type="coding")
    assert phases == []  # no interview phases, all coding


# ----- learning path -----
def test_learning_path_filters_low_scores():
    transcript = [
        {"phase": "Technical", "question": "Explain Python decorators", "feedback": "**Score**: 5/10\nNeeds work."},
        {"phase": "Technical", "question": "What is REST API?", "feedback": "**Score**: 8/10\nGreat answer."},
        {"phase": "Behavioural", "question": "Tell me about teamwork", "feedback": "**Score**: 4/10\nVague answer."},
    ]
    # get_learning_path calls web_search which needs network; test the filtering logic
    weak_areas = []
    for item in transcript:
        score = extract_score(item.get("feedback", ""))
        if score is not None and score < 7.0:
            weak_areas.append(item["question"][:80])
    assert len(weak_areas) == 2
    assert "decorators" in weak_areas[0]
    assert "teamwork" in weak_areas[1]


# ----- resume persistence -----
def test_save_and_load_resume():
    save_resume("testuser_resume", "I have 5 years experience in Python and ML.")
    loaded = load_resume("testuser_resume")
    assert "5 years" in loaded
    assert "Python" in loaded


def test_load_resume_no_file():
    assert load_resume("nonexistent_user_xyz") == ""


# ----- asked questions dedup -----
def test_asked_questions_tracking():
    save_asked_questions("testuser_dedup", ["What is Python?", "Explain REST API."])
    save_asked_questions("testuser_dedup", ["How does Docker work?"])
    asked = load_asked_questions("testuser_dedup")
    assert "what is python?" in asked
    assert "explain rest api." in asked
    assert "how does docker work?" in asked
    assert len(asked) == 3


def test_asked_questions_empty_user():
    asked = load_asked_questions("no_history_user_xyz")
    assert asked == set()


# ----- question parsing -----
def test_parse_numbered_questions():
    text = "1. What is your experience with Python?\n2. How do you handle testing in production?\n3. Explain your CI/CD pipeline design approach."
    parsed = _parse_numbered_questions(text)
    assert len(parsed) == 3
    assert "Python" in parsed[0]


def test_parse_numbered_questions_strips_numbers():
    text = "1) Tell me about your background.\n2) What motivates you?"
    parsed = _parse_numbered_questions(text)
    assert not parsed[0].startswith("1")


# ----- phased batch parsing -----
def test_parse_phased_output_headers():
    text = (
        "## Introduction\n"
        "1. Walk me through your background in Python.\n"
        "2. What draws you to AI engineering roles?\n"
        "## Technical\n"
        "1. How would you design a scalable RAG pipeline?\n"
        "2. Explain async vs sync processing trade-offs.\n"
        "## Closing\n"
        "1. What questions do you have for the team?\n"
    )
    parsed = _parse_phased_output(text, ["Introduction", "Technical", "Closing"])
    assert len(parsed["Introduction"]) == 2
    assert len(parsed["Technical"]) == 2
    assert len(parsed["Closing"]) == 1
    assert "Python" in parsed["Introduction"][0]


def test_parse_phased_output_bracket_and_colon_headers():
    text = (
        "[Behavioural]\n"
        "- Tell me about a conflict you resolved on a team.\n"
        "Technical:\n"
        "- How do you debug a production incident effectively?\n"
    )
    parsed = _parse_phased_output(text, ["Behavioural", "Technical"])
    assert len(parsed["Behavioural"]) == 1
    assert len(parsed["Technical"]) == 1


# ----- batch evaluation -----
def test_evaluate_mock_batch(monkeypatch):
    from tests.conftest import FakeChain
    from interview_chatbot_lg import service

    monkeypatch.setattr(service, "build_evaluation_chain",
                        lambda *a, **k: FakeChain("**Score**: 8/10\nGood."))
    monkeypatch.setattr(service, "build_code_evaluation_chain",
                        lambda *a, **k: FakeChain("**Score**: 6/10\nWorks."))

    transcript = [
        {"phase": "Technical", "question": "Explain decorators", "answer": "They wrap funcs", "type": "interview"},
        {"phase": "Coding", "question": "Missing number", "type": "coding",
         "code": "print(sum(range(1,6)) - sum([1,2,4,5]))", "problem": "Find missing number"},
    ]
    out = service.evaluate_mock_batch(transcript, topic="Python")
    assert out[0]["feedback"].startswith("**Score**: 8/10")
    assert out[1]["feedback"].startswith("**Score**: 6/10")
    assert "run" in out[1]  # coding item gets execution output


# ----- question bank dedup -----
def test_question_bank_excludes_asked():
    from interview_chatbot_lg.tools.question_bank import retrieve_seed_questions

    # Get some questions
    first = retrieve_seed_questions("introduction", "Python Developer", "", limit=3)
    assert len(first) > 0

    # Exclude them and get more — should be different
    exclude = {q.strip().lower() for q in first}
    second = retrieve_seed_questions("introduction", "Python Developer", "", limit=3, exclude=exclude)
    for q in second:
        assert q.strip().lower() not in exclude
