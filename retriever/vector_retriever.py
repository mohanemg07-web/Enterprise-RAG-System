"""FAISS vector similarity retriever."""

from typing import List

import faiss
import numpy as np

from pdf_parser.chunker import Chunk
from retriever.bm25_retriever import ScoredChunk


class VectorRetriever:
    """FAISS-based vector similarity retriever."""

    def __init__(self, chunks: List[Chunk], embeddings: np.ndarray):
        """
        Initialize with pre-computed chunk embeddings.

        Args:
            chunks: Document chunks.
            embeddings: numpy array of shape (n_chunks, dimensions).
        """
        self.chunks = chunks
        self.embeddings = embeddings

        # Normalize embeddings for cosine similarity via inner product
        faiss.normalize_L2(self.embeddings)

        # Build FAISS index (inner product = cosine sim after L2 norm)
        self.dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(self.embeddings)

    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> List[ScoredChunk]:
        """
        Search for most similar chunks to the query embedding.

        Args:
            query_embedding: Query vector of shape (dimensions,).
            top_k: Number of top results to return.

        Returns:
            List of ScoredChunk sorted by descending similarity.
        """
        # Normalize query embedding
        query_vec = query_embedding.reshape(1, -1).copy()
        faiss.normalize_L2(query_vec)

        scores, indices = self.index.search(query_vec, min(top_k, len(self.chunks)))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:  # FAISS returns -1 for empty slots
                results.append(ScoredChunk(
                    chunk=self.chunks[idx],
                    score=float(score),
                ))

        return results
