from interview_chatbot.tools import ResumeRetrieverTool
from interview_chatbot.tools.web_search_tool import SearchResult, format_results
from tests.conftest import SAMPLE_RESUME


def test_resume_retriever_finds_relevant_chunk():
    tool = ResumeRetrieverTool(resume_text=SAMPLE_RESUME)
    out = tool._run("technical skills python aws")
    assert "Python" in out or "AWS" in out


def test_resume_retriever_empty_resume():
    tool = ResumeRetrieverTool(resume_text="")
    assert "No resume content" in tool._run("anything")


def test_resume_retriever_no_match_falls_back():
    tool = ResumeRetrieverTool(resume_text=SAMPLE_RESUME)
    out = tool._run("zzz nonexistent terms qqq")
    assert out  # falls back to head of resume rather than empty


def test_format_results_empty():
    assert "No web results" in format_results("query", [])


def test_format_results_with_data():
    results = [SearchResult("Title", "http://example.com", "A snippet")]
    formatted = format_results("query", results)
    assert "Title" in formatted
    assert "http://example.com" in formatted


def test_web_search_handles_no_backend(monkeypatch):
    # Simulate the ddgs import failing -> graceful empty list, no exception.
    import builtins
    import interview_chatbot.tools.web_search_tool as ws

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "ddgs":
            raise ImportError("simulated")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert ws.web_search("python") == []


def test_mcp_load_disabled_without_config():
    from interview_chatbot.tools import load_mcp_tools

    # No MCP_CONFIG_PATH set -> returns empty list.
    assert load_mcp_tools() == []
