"""Semantic chunking of extracted PDF pages."""

from dataclasses import dataclass
from typing import List

from pdf_parser.parser import PageText
from utils.config import config


@dataclass
class Chunk:
    """A text chunk with source metadata for citation grounding."""
    text: str
    source_file: str
    page_number: int
    chunk_index: int


def _split_into_paragraphs(text: str) -> List[str]:
    """Split text on double-newlines (paragraph boundaries)."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    return paragraphs


def chunk_document(
    pages: List[PageText],
    source_file: str,
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> List[Chunk]:
    """
    Split extracted pages into overlapping chunks suitable for retrieval.

    Strategy:
      1. Split each page into paragraphs.
      2. Accumulate paragraphs into chunks respecting the token budget.
      3. Apply overlap by carrying trailing words from previous chunk.

    Args:
        pages: List of PageText from the parser.
        source_file: Original filename for citation metadata.
        chunk_size: Max characters per chunk (default from config).
        chunk_overlap: Overlap characters between chunks (default from config).

    Returns:
        List of Chunk objects with metadata.
    """
    chunk_size = chunk_size or config.CHUNK_SIZE
    chunk_overlap = chunk_overlap or config.CHUNK_OVERLAP

    chunks: List[Chunk] = []
    chunk_index = 0

    for page in pages:
        paragraphs = _split_into_paragraphs(page.text)
        if not paragraphs:
            continue

        current_text = ""
        for para in paragraphs:
            # If adding this paragraph would exceed the limit, finalize current chunk
            if current_text and len(current_text) + len(para) + 1 > chunk_size:
                chunks.append(Chunk(
                    text=current_text.strip(),
                    source_file=source_file,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                ))
                chunk_index += 1

                # Carry overlap from end of current chunk
                overlap_text = current_text[-chunk_overlap:] if chunk_overlap > 0 else ""
                current_text = overlap_text + " " + para
            else:
                if current_text:
                    current_text += "\n\n" + para
                else:
                    current_text = para

        # Finalize last chunk from this page
        if current_text.strip():
            chunks.append(Chunk(
                text=current_text.strip(),
                source_file=source_file,
                page_number=page.page_number,
                chunk_index=chunk_index,
            ))
            chunk_index += 1

    return chunks
