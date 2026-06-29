from interview_chatbot.config import get_settings
from interview_chatbot.utils import build_report_pdf
from interview_chatbot.utils.pdf_reader import extract_text_from_pdf


def test_settings_defaults_to_ollama():
    settings = get_settings()
    assert settings.llm_model == "ollama/llama3.2"
    assert settings.is_local_llm is True


def test_report_pdf_is_valid_bytes():
    pdf = build_report_pdf("Test Report", {"Section A": "Line 1\nLine 2", "Section B": "More"})
    assert isinstance(pdf, bytes)
    assert pdf[:4] == b"%PDF"  # PDF magic header


def test_report_pdf_escapes_html():
    # Should not raise even with angle brackets / ampersands in content.
    pdf = build_report_pdf("T", {"S": "a < b & c > d **bold**"})
    assert pdf[:4] == b"%PDF"


def test_pdf_roundtrip(tmp_path):
    # Build a PDF then read text back out.
    pdf_bytes = build_report_pdf("Roundtrip", {"Body": "Hello PDF World"})
    p = tmp_path / "doc.pdf"
    p.write_bytes(pdf_bytes)
    text = extract_text_from_pdf(str(p))
    assert "Hello" in text


def test_llm_factory_builds(monkeypatch):
    # Building the LLM object must not require a live server.
    from interview_chatbot.llm import get_llm

    llm = get_llm()
    assert llm is not None
