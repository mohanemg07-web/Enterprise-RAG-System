"""Hybrid retriever combining BM25 and vector search with RRF."""

from typing import Dict, List

import numpy as np

from pdf_parser.chunker import Chunk
from retriever.bm25_retriever import BM25Retriever, ScoredChunk
from retriever.vector_retriever import VectorRetriever
from utils.config import config


class HybridRetriever:
    """
    Combines BM25 keyword search and FAISS vector search
    using Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        vector_retriever: VectorRetriever,
    ):
        self.bm25 = bm25_retriever
        self.vector = vector_retriever

    def search(
        self,
        query: str,
        query_embedding: np.ndarray,
        top_k: int = None,
        rrf_k: int = None,
    ) -> List[ScoredChunk]:
        """
        Perform hybrid search combining BM25 and vector results via RRF.

        RRF formula: score(d) = Σ 1 / (k + rank(d))

        Args:
            query: Text query for BM25.
            query_embedding: Embedding vector for semantic search.
            top_k: Number of final results to return.
            rrf_k: RRF constant (default 60).

        Returns:
            List of ScoredChunk with fused scores, sorted descending.
        """
        top_k = top_k or config.TOP_K
        rrf_k = rrf_k or config.RRF_K

        # Retrieve from both systems (fetch more candidates for fusion)
        fetch_k = top_k * 3
        bm25_results = self.bm25.search(query, top_k=fetch_k)
        vector_results = self.vector.search(query_embedding, top_k=fetch_k)

        # Build RRF scores keyed by chunk_index
        rrf_scores: Dict[int, float] = {}
        chunk_map: Dict[int, Chunk] = {}

        for rank, scored in enumerate(bm25_results):
            idx = scored.chunk.chunk_index
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1.0 / (rrf_k + rank + 1)
            chunk_map[idx] = scored.chunk

        for rank, scored in enumerate(vector_results):
            idx = scored.chunk.chunk_index
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1.0 / (rrf_k + rank + 1)
            chunk_map[idx] = scored.chunk

        # Sort by fused score descending
        sorted_indices = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

        results = []
        for idx in sorted_indices[:top_k]:
            results.append(ScoredChunk(
                chunk=chunk_map[idx],
                score=rrf_scores[idx],
            ))

        return results
