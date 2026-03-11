"""RAG pipeline orchestrator."""

from typing import AsyncGenerator, Dict, List, Any

from openai import OpenAI

from embeddings.embedder import EmbeddingService
from pdf_parser.chunker import Chunk
from rag_pipeline.prompts import SYSTEM_PROMPT, build_context_prompt
from retriever.bm25_retriever import ScoredChunk
from retriever.hybrid_retriever import HybridRetriever
from utils.config import config


class RAGPipeline:
    """
    Full RAG pipeline: query → embed → retrieve → generate.

    Orchestrates the hybrid retrieval and LLM generation with
    strict hallucination prevention guardrails.
    """

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        embedding_service: EmbeddingService,
    ):
        self.retriever = hybrid_retriever
        self.embedder = embedding_service
        self.client = OpenAI(api_key=config.OPENAI_API_KEY)
        self.model = config.LLM_MODEL

    def retrieve(self, query: str) -> List[ScoredChunk]:
        """
        Retrieve relevant chunks for a query.

        Args:
            query: User's question.

        Returns:
            List of scored chunks from hybrid retrieval.
        """
        query_embedding = self.embedder.embed_query(query)
        return self.retriever.search(query, query_embedding)

    async def generate_stream(self, query: str) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Execute full RAG pipeline with streaming LLM response.

        Yields dicts with keys:
            - "type": "token" | "sources" | "done"
            - "content": token text (for "token" type)
            - "sources": list of source metadata (for "sources" type)
        """
        # Step 1: Retrieve relevant chunks
        scored_chunks = self.retrieve(query)
        chunks = [sc.chunk for sc in scored_chunks]

        # Step 2: Build prompt
        user_prompt = build_context_prompt(query, chunks)

        # Step 3: Extract source metadata
        sources = []
        seen = set()
        for chunk in chunks:
            key = (chunk.source_file, chunk.page_number)
            if key not in seen:
                seen.add(key)
                sources.append({
                    "file": chunk.source_file,
                    "page": chunk.page_number,
                })

        # Step 4: Yield sources first so frontend can display them
        yield {"type": "sources", "sources": sources}

        # Step 5: Stream LLM response
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            stream=True,
            temperature=0.1,  # Low temperature for factual accuracy
            max_tokens=2048,
        )

        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield {
                    "type": "token",
                    "content": chunk.choices[0].delta.content,
                }

        yield {"type": "done"}
