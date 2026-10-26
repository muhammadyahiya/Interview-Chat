"""PDF report generation for interview-prep sessions."""
from __future__ import annotations

import io
import re
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def _clean(text: str) -> str:
    """Escape characters that break reportlab's mini-HTML paragraph parser."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # Convert markdown-ish bold **x** to <b>x</b>
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    return text


def build_report_pdf(title: str, sections: dict[str, str]) -> bytes:
    """Render a multi-section report to PDF and return the raw bytes.

    ``sections`` maps a heading to its (possibly multi-line) text body.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
    )
    styles = getSampleStyleSheet()
    heading_style = ParagraphStyle(
        "SectionHeading", parent=styles["Heading2"], spaceBefore=14, spaceAfter=6
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["BodyText"], leading=15, spaceAfter=6
    )

    elements = [
        Paragraph(_clean(title), styles["Title"]),
        Paragraph(
            f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            styles["Normal"],
        ),
        Spacer(1, 0.5 * cm),
    ]

    for heading, body in sections.items():
        elements.append(Paragraph(_clean(heading), heading_style))
        for line in (body or "").split("\n"):
            line = line.strip()
            if line:
                elements.append(Paragraph(_clean(line), body_style))
            else:
                elements.append(Spacer(1, 0.2 * cm))

    doc.build(elements)
    return buffer.getvalue()
