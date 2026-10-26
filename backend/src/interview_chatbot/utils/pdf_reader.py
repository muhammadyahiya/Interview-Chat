"""Resume / document text extraction from uploaded PDFs."""
from __future__ import annotations

from typing import IO

from pypdf import PdfReader


def extract_text_from_pdf(source: str | IO[bytes]) -> str:
    """Extract plain text from a PDF.

    ``source`` may be a filesystem path or a file-like object (e.g. a Streamlit
    ``UploadedFile``). Returns the concatenated text of all pages.
    """
    reader = PdfReader(source)
    parts: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            parts.append(text)
    return "\n".join(parts).strip()
