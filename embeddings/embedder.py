"""OpenAI embedding service wrapper."""

from typing import List

import numpy as np
from openai import OpenAI

from utils.config import config


class EmbeddingService:
    """Generates embeddings via OpenAI API with batching support."""

    def __init__(self):
        self.client = OpenAI(api_key=config.OPENAI_API_KEY)
        self.model = config.EMBEDDING_MODEL
        self.dimensions = config.EMBEDDING_DIMENSIONS

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts in batches.

        Args:
            texts: List of text strings to embed.

        Returns:
            numpy array of shape (len(texts), dimensions).
        """
        if not texts:
            return np.array([]).reshape(0, self.dimensions)

        all_embeddings = []
        batch_size = 100  # OpenAI batch limit

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = self.client.embeddings.create(
                model=self.model,
                input=batch,
                dimensions=self.dimensions,
            )
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)

        return np.array(all_embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a single query string.

        Args:
            query: The search query.

        Returns:
            numpy array of shape (dimensions,).
        """
        response = self.client.embeddings.create(
            model=self.model,
            input=[query],
            dimensions=self.dimensions,
        )
        return np.array(response.data[0].embedding, dtype=np.float32)
