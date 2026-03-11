"""FastAPI application – PaperQuery API."""

import json
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from api.session import SessionManager
from embeddings.embedder import EmbeddingService
from pdf_parser.chunker import chunk_document
from pdf_parser.parser import extract_text
from rag_pipeline.pipeline import RAGPipeline
from retriever.bm25_retriever import BM25Retriever
from retriever.hybrid_retriever import HybridRetriever
from retriever.vector_retriever import VectorRetriever
from utils.config import config


# Global instances
session_manager = SessionManager()
embedding_service = EmbeddingService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    print("🚀 PaperQuery API starting up...")
    yield
    print("👋 PaperQuery API shutting down...")


app = FastAPI(
    title="PaperQuery API",
    description="Enterprise RAG for Research Papers",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    """Request body for the /api/query endpoint."""
    session_id: str
    question: str


# ──────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────

@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "PaperQuery"}


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF and build the retrieval index for a new session.

    Returns session_id, filename, and chunk_count.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    start_time = time.time()

    # Read PDF bytes
    pdf_bytes = await file.read()
    if len(pdf_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    try:
        # Step 1: Extract text
        pages = extract_text(pdf_bytes)
        if not pages:
            raise HTTPException(
                status_code=400,
                detail="Could not extract text from the PDF. The file may be scanned/image-based.",
            )

        # Step 2: Chunk document
        chunks = chunk_document(pages, source_file=file.filename)
        if not chunks:
            raise HTTPException(status_code=400, detail="No text chunks could be created.")

        # Step 3: Generate embeddings
        chunk_texts = [c.text for c in chunks]
        embeddings = embedding_service.embed_texts(chunk_texts)

        # Step 4: Build retrievers
        bm25_retriever = BM25Retriever(chunks)
        vector_retriever = VectorRetriever(chunks, embeddings)
        hybrid_retriever = HybridRetriever(bm25_retriever, vector_retriever)

        # Step 5: Build pipeline
        pipeline = RAGPipeline(hybrid_retriever, embedding_service)

        # Step 6: Create session
        session_id = session_manager.create_session(
            filename=file.filename,
            pipeline=pipeline,
            chunk_count=len(chunks),
        )

        processing_time = round(time.time() - start_time, 2)

        return JSONResponse(content={
            "session_id": session_id,
            "filename": file.filename,
            "pages_extracted": len(pages),
            "chunks_created": len(chunks),
            "processing_time_seconds": processing_time,
        })

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(e)}")


@app.post("/api/query")
async def query_papers(request: QueryRequest):
    """
    Query uploaded papers with streaming SSE response.

    Expects JSON body: {"session_id": "...", "question": "..."}
    Returns Server-Sent Events stream.
    """
    session = session_manager.get_session(request.session_id)
    if not session:
        raise HTTPException(
            status_code=404,
            detail="Session not found or expired. Please upload a PDF first.",
        )

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    async def event_generator():
        try:
            async for event in session.pipeline.generate_stream(request.question):
                yield {"data": json.dumps(event)}
        except Exception as e:
            yield {"data": json.dumps({"type": "error", "content": str(e)})}

    return EventSourceResponse(event_generator())


# Serve frontend static files
import os
frontend_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
if os.path.exists(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")


# ──────────────────────────────────────────────
# Run with: python -m api.main
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=config.HOST,
        port=config.PORT,
        reload=True,
    )
