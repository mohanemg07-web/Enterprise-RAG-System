"""BM25 keyword-based retriever."""

from dataclasses import dataclass
from typing import List

from rank_bm25 import BM25Okapi

from pdf_parser.chunker import Chunk


@dataclass
class ScoredChunk:
    """A chunk with a relevance score."""
    chunk: Chunk
    score: float


class BM25Retriever:
    """BM25 keyword retriever over document chunks."""

    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        # Tokenize on whitespace (lowercase)
        self.tokenized_corpus = [
            chunk.text.lower().split() for chunk in chunks
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query: str, top_k: int = 10) -> List[ScoredChunk]:
        """
        Search chunks using BM25 keyword matching.

        Args:
            query: Search query string.
            top_k: Number of top results to return.

        Returns:
            List of ScoredChunk sorted by descending score.
        """
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = scores.argsort()[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append(ScoredChunk(
                    chunk=self.chunks[idx],
                    score=float(scores[idx]),
                ))

        return results
