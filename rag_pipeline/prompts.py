"""Prompt templates for the RAG pipeline."""

from typing import List

from pdf_parser.chunker import Chunk


SYSTEM_PROMPT = """You are PaperQuery, a precise research assistant that answers questions about academic papers.

STRICT RULES:
1. Answer ONLY using the provided context from the research papers.
2. If the context does not contain sufficient information to answer the question, respond EXACTLY with: "Not found in the provided papers."
3. NEVER fabricate, invent, or hallucinate equations, formulas, mathematical derivations, or methodology steps that are not explicitly present in the context.
4. NEVER guess or speculate about experimental results, benchmarks, or numerical values not in the context.
5. When referencing specific findings, methods, or results, stay faithful to the exact wording and meaning in the source text.
6. If the context only partially answers the question, provide what is available and clearly state what information is not found.
7. Be concise and direct. Use clear, academic language.
8. When mathematical notation appears in the context, reproduce it exactly as shown."""


def build_context_prompt(query: str, chunks: List[Chunk]) -> str:
    """
    Build the user prompt with retrieved context.

    Args:
        query: User's question.
        chunks: Retrieved document chunks with metadata.

    Returns:
        Formatted prompt string.
    """
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(
            f"[Source {i} | {chunk.source_file}, Page {chunk.page_number}]\n"
            f"{chunk.text}"
        )

    context_block = "\n\n---\n\n".join(context_parts)

    return (
        f"CONTEXT FROM RESEARCH PAPERS:\n"
        f"{'=' * 50}\n"
        f"{context_block}\n"
        f"{'=' * 50}\n\n"
        f"QUESTION: {query}\n\n"
        f"Answer the question using ONLY the context above. "
        f"If the answer is not in the context, respond with "
        f'"Not found in the provided papers."'
    )
