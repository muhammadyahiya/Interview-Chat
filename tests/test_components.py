"""Unit tests for framework-agnostic components (no live LLM/network)."""
import pytest

from interview_chatbot_lg.auth import AuthError, get_user_store
from interview_chatbot_lg.config import get_settings
from interview_chatbot_lg.skills import get_skill_registry
from interview_chatbot_lg.tools import ResumeRetriever, retrieve_seed_questions
from interview_chatbot_lg.tools.web_search import SearchResult, format_results
from interview_chatbot_lg.utils import build_report_pdf, extract_text_from_pdf
from tests.conftest import SAMPLE_RESUME


# ----- config -----
def test_settings_defaults():
    s = get_settings()
    assert s.llm_model == "llama3.2"
    assert s.llm_num_parallel >= 1


# ----- auth -----
def test_auth_register_authenticate():
    store = get_user_store()
    store.register("alice", "secret123", "Alice", "a@x.com", "Dev")
    assert store.authenticate("alice", "secret123").full_name == "Alice"


def test_auth_rejects_bad_password():
    store = get_user_store()
    store.register("bob", "pw1234")
    with pytest.raises(AuthError):
        store.authenticate("bob", "nope")


# ----- skills -----
def test_skills_seed_and_combine():
    reg = get_skill_registry()
    assert any("STAR" in s.name for s in reg.list_skills())
    reg.add_skill("Cloud", "c", "Probe AWS depth.")
    combined = reg.combined_instructions(["cloud"])
    assert "AWS" in combined


# ----- resume RAG -----
def test_resume_retriever():
    r = ResumeRetriever(SAMPLE_RESUME)
    assert "Python" in r.search("python fastapi skills") or "FastAPI" in r.search("python")
    assert r.full_text()


def test_resume_retriever_empty():
    assert ResumeRetriever("").search("x") == ""


# ----- question bank -----
def test_question_bank_technical_grounding():
    qs = retrieve_seed_questions("technical", "Senior Python Developer", "fastapi aws docker", limit=3)
    assert len(qs) == 3
    assert all(isinstance(q, str) and q for q in qs)


def test_question_bank_unknown_phase():
    assert retrieve_seed_questions("nonexistent", "role", "", limit=3) == []


# ----- web search formatting -----
def test_format_results():
    assert "No web results" in format_results("q", [])
    out = format_results("q", [SearchResult("T", "http://e.com", "snip")])
    assert "T" in out and "http://e.com" in out


# ----- report -----
def test_report_pdf():
    pdf = build_report_pdf("Report", {"A": "line", "B": "x < y & z"})
    assert pdf[:4] == b"%PDF"


def test_pdf_roundtrip(tmp_path):
    pdf = build_report_pdf("R", {"Body": "Hello PDF"})
    p = tmp_path / "d.pdf"
    p.write_bytes(pdf)
    assert "Hello" in extract_text_from_pdf(str(p))


# ----- MCP disabled -----
def test_mcp_disabled_by_default():
    from interview_chatbot_lg.tools import load_mcp_tools

    assert load_mcp_tools() == []
