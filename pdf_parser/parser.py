"""PDF text extraction using pdfplumber."""

from dataclasses import dataclass, field
import io
import re
from typing import List

import pdfplumber


@dataclass
class PageText:
    """Extracted text from a single PDF page."""
    page_number: int
    text: str


def clean_text(text: str) -> str:
    """Normalize whitespace and remove common PDF artifacts."""
    # Collapse multiple spaces/tabs into single space
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ newlines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Remove trailing whitespace per line
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return text.strip()


def extract_text(pdf_bytes: bytes) -> List[PageText]:
    """
    Extract text from a PDF file's raw bytes.

    Args:
        pdf_bytes: Raw bytes of the PDF file.

    Returns:
        List of PageText objects, one per page with non-empty text.
    """
    pages: List[PageText] = []

    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for i, page in enumerate(pdf.pages):
            raw_text = page.extract_text() or ""
            cleaned = clean_text(raw_text)
            if cleaned:
                pages.append(PageText(page_number=i + 1, text=cleaned))

    return pages
