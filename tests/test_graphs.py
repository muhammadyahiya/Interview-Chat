"""Tests for the LangGraph orchestration using stubbed chains/search."""
from tests.conftest import FakeChain, SAMPLE_RESUME


def test_interview_graph_parallel_branches(monkeypatch):
    """All four sections are produced; branches write distinct keys (fan-in works)."""
    import interview_chatbot_lg.graph.interview_graph as ig

    monkeypatch.setattr(ig, "build_resume_analysis_chain", lambda *a, **k: FakeChain("ANALYSIS"))
    monkeypatch.setattr(ig, "build_skills_chain", lambda *a, **k: FakeChain("SKILLS"))
    # Questions chain is reused for both HR and technical.
    monkeypatch.setattr(ig, "build_questions_chain", lambda *a, **k: FakeChain("QUESTIONS"))

    result = ig.run_interview_graph("Python Developer", SAMPLE_RESUME, skills_hint="")
    assert result["analysis"] == "ANALYSIS"
    assert result["skills"] == "SKILLS"
    assert result["hr_questions"] == "QUESTIONS"
    assert result["technical_questions"] == "QUESTIONS"


def test_interview_graph_branch_failure_isolated(monkeypatch):
    """A failing branch must not abort the others (graceful fallback)."""
    import interview_chatbot_lg.graph.interview_graph as ig

    class Boom:
        def invoke(self, *a, **k):
            raise RuntimeError("model down")

    monkeypatch.setattr(ig, "build_resume_analysis_chain", lambda *a, **k: FakeChain("ANALYSIS"))
    monkeypatch.setattr(ig, "build_skills_chain", lambda *a, **k: Boom())
    monkeypatch.setattr(ig, "build_questions_chain", lambda *a, **k: FakeChain("QUESTIONS"))

    result = ig.run_interview_graph("Dev", SAMPLE_RESUME)
    assert result["analysis"] == "ANALYSIS"
    assert "unavailable" in result["skills"]
    assert result["hr_questions"] == "QUESTIONS"


def test_research_graph_mapreduce(monkeypatch):
    """plan -> parallel search (Send) -> synthesize; findings accumulate via reducer."""
    import interview_chatbot_lg.graph.research_graph as rg
    from interview_chatbot_lg.tools.web_search import SearchResult

    monkeypatch.setattr(
        rg,
        "build_subquery_chain",
        lambda *a, **k: FakeChain("fastapi basics\nfastapi async\nfastapi testing"),
    )

    captured_findings = {}

    def fake_search(query, max_results=3):
        return [SearchResult(f"title-{query}", "http://e.com", "snippet")]

    monkeypatch.setattr(rg, "web_search", fake_search)

    class SynthChain:
        def invoke(self, inputs, *a, **k):
            captured_findings["findings"] = inputs["findings"]
            return "BRIEFING"

    monkeypatch.setattr(rg, "build_synthesis_chain", lambda *a, **k: SynthChain())

    out = rg.run_research_graph("FastAPI interview")
    assert out == "BRIEFING"
    # Three sub-queries -> three findings blocks accumulated by the reducer.
    assert captured_findings["findings"].count("Web search results") == 3


def test_research_graph_no_findings(monkeypatch):
    import interview_chatbot_lg.graph.research_graph as rg

    monkeypatch.setattr(rg, "build_subquery_chain", lambda *a, **k: FakeChain("alpha query\nbeta query"))
    monkeypatch.setattr(rg, "web_search", lambda *a, **k: [])  # nothing found

    out = rg.run_research_graph("obscure topic")
    assert "Could not gather" in out


def test_interview_graph_compiles():
    from interview_chatbot_lg.graph import build_interview_graph, build_research_graph

    assert build_interview_graph() is not None
    assert build_research_graph() is not None
