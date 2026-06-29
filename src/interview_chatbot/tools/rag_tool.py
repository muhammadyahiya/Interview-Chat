"""Resume retriever tool — lightweight keyword RAG over resume chunks.

Avoids external embedding services so it runs fully offline alongside a local
Ollama model. Chunks the resume once and scores chunks by query-term overlap.
"""
from __future__ import annotations

import re
from collections import Counter

from crewai.tools import BaseTool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import PrivateAttr

_TOKEN_RE = re.compile(r"[a-z0-9+#.]+")
_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was",
    "what", "your", "you", "about", "into", "their", "have", "has",
}


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


class ResumeRetrieverTool(BaseTool):
    """Searches the candidate's resume for relevant passages."""

    name: str = "Resume Retriever"
    description: str = (
        "Search the candidate's resume for relevant information. Pass a short "
        "query describing what you need, e.g. 'technical skills', "
        "'work experience', or 'education background'."
    )

    _chunks: list[str] = PrivateAttr(default_factory=list)

    def __init__(self, resume_text: str, **kwargs):
        super().__init__(**kwargs)
        splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=60)
        self._chunks = [c for c in splitter.split_text(resume_text or "") if c.strip()]

    def search(self, query: str, top_k: int = 3) -> str:
        """Return the ``top_k`` most relevant resume chunks for ``query``."""
        if not self._chunks:
            return "No resume content available."
        query_terms = Counter(_tokenize(query))
        if not query_terms:
            return "\n---\n".join(self._chunks[:top_k])

        scored: list[tuple[int, str]] = []
        for chunk in self._chunks:
            chunk_terms = _tokenize(chunk)
            score = sum(chunk_terms.count(term) for term in query_terms)
            scored.append((score, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)

        if scored[0][0] == 0:  # nothing matched — fall back to head of resume
            return "\n---\n".join(self._chunks[:top_k])
        return "\n---\n".join(chunk for score, chunk in scored[:top_k] if score > 0)

    def _run(self, query: str) -> str:
        return self.search(query)
