"""Session management for independent user sessions."""

import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, Optional

from embeddings.embedder import EmbeddingService
from rag_pipeline.pipeline import RAGPipeline
from retriever.hybrid_retriever import HybridRetriever
from utils.config import config


@dataclass
class Session:
    """Represents a user session with its RAG pipeline."""
    session_id: str
    filename: str
    pipeline: RAGPipeline
    chunk_count: int
    created_at: float = field(default_factory=time.time)


class SessionManager:
    """
    In-memory session store for independent user sessions.

    Each session holds its own retriever and RAG pipeline
    built from the uploaded PDF.
    """

    def __init__(self):
        self._sessions: Dict[str, Session] = {}
        self._ttl_seconds = config.SESSION_TTL_MINUTES * 60

    def create_session(
        self,
        filename: str,
        pipeline: RAGPipeline,
        chunk_count: int,
    ) -> str:
        """
        Create a new session and return its ID.

        Args:
            filename: Name of the uploaded PDF.
            pipeline: Configured RAG pipeline for this session.
            chunk_count: Number of chunks extracted from the PDF.

        Returns:
            Unique session ID string.
        """
        self._cleanup_expired()

        session_id = str(uuid.uuid4())
        self._sessions[session_id] = Session(
            session_id=session_id,
            filename=filename,
            pipeline=pipeline,
            chunk_count=chunk_count,
        )
        return session_id

    def get_session(self, session_id: str) -> Optional[Session]:
        """
        Retrieve a session by ID, or None if expired/missing.

        Args:
            session_id: Session ID to look up.

        Returns:
            Session object or None.
        """
        self._cleanup_expired()
        return self._sessions.get(session_id)

    def _cleanup_expired(self):
        """Remove sessions older than TTL."""
        now = time.time()
        expired = [
            sid for sid, session in self._sessions.items()
            if now - session.created_at > self._ttl_seconds
        ]
        for sid in expired:
            del self._sessions[sid]
