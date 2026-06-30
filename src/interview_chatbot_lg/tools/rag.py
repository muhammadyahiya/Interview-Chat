"""Resume retriever — deterministic keyword RAG over resume chunks.

Runs fully offline. We deliberately avoid forcing the small local model to call
a retriever tool (unreliable); instead the graph pre-retrieves context and feeds
it into prompts as text.
"""
from __future__ import annotations

import re
from collections import Counter

from langchain_text_splitters import RecursiveCharacterTextSplitter

_TOKEN_RE = re.compile(r"[a-z0-9+#.]+")
_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was",
    "what", "your", "you", "about", "into", "their", "have", "has",
}


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


class ResumeRetriever:
    """Chunk a resume once and return the most relevant passages for a query."""

    def __init__(self, resume_text: str):
        splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=60)
        self.chunks = [c for c in splitter.split_text(resume_text or "") if c.strip()]

    def search(self, query: str, top_k: int = 4) -> str:
        if not self.chunks:
            return ""
        query_terms = Counter(_tokenize(query))
        if not query_terms:
            return "\n---\n".join(self.chunks[:top_k])
        scored: list[tuple[int, str]] = []
        for chunk in self.chunks:
            terms = _tokenize(chunk)
            score = sum(terms.count(t) for t in query_terms)
            scored.append((score, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        if scored[0][0] == 0:
            return "\n---\n".join(self.chunks[:top_k])
        return "\n---\n".join(c for s, c in scored[:top_k] if s > 0)

    def full_text(self, max_chars: int = 4000) -> str:
        """Return the (truncated) full resume — small resumes fit fine in context."""
        text = "\n".join(self.chunks)
        return text[:max_chars]
