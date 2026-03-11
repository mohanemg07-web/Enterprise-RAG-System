# PaperQuery Architecture

## System Overview

PaperQuery is an enterprise-grade Retrieval Augmented Generation (RAG) system designed for querying academic research papers with strict citation grounding and hallucination prevention.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                          USER INTERFACE                             │
│  ┌──────────────┐  ┌──────────────────────────────────────────────┐ │
│  │   Sidebar     │  │            Chat Interface                    │ │
│  │  ┌──────────┐ │  │  ┌────────────────────────────────────────┐ │ │
│  │  │ PDF      │ │  │  │  Message Bubbles (Streaming SSE)       │ │ │
│  │  │ Upload   │ │  │  │  - User questions                      │ │ │
│  │  │ (Drag &  │ │  │  │  - AI responses with source tags       │ │ │
│  │  │  Drop)   │ │  │  │  - Typing indicators                   │ │ │
│  │  └──────────┘ │  │  └────────────────────────────────────────┘ │ │
│  │  ┌──────────┐ │  │  ┌────────────────────────────────────────┐ │ │
│  │  │ Session  │ │  │  │  Query Input Bar                       │ │ │
│  │  │ Info     │ │  │  └────────────────────────────────────────┘ │ │
│  │  └──────────┘ │  └──────────────────────────────────────────────┘ │
│  └──────────────┘                                                    │
└──────────────┬───────────────────────────────┬──────────────────────┘
               │ POST /api/upload              │ POST /api/query
               ▼                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        FastAPI Backend                               │
│                                                                      │
│  ┌─────────────────────────────┐  ┌────────────────────────────────┐│
│  │   INGESTION PIPELINE        │  │   QUERY PIPELINE               ││
│  │                             │  │                                ││
│  │  PDF Upload                 │  │  User Question                 ││
│  │      │                      │  │      │                         ││
│  │      ▼                      │  │      ▼                         ││
│  │  ┌──────────┐               │  │  ┌──────────────┐             ││
│  │  │pdfplumber│ Text Extract  │  │  │ Query Embed  │             ││
│  │  └────┬─────┘               │  │  │ (OpenAI)     │             ││
│  │       │                     │  │  └──────┬───────┘             ││
│  │       ▼                     │  │         │                      ││
│  │  ┌──────────┐               │  │         ▼                      ││
│  │  │ Semantic │ Paragraph +   │  │  ┌──────────────┐             ││
│  │  │ Chunker  │ Overlap Split │  │  │   Hybrid     │             ││
│  │  └────┬─────┘               │  │  │  Retriever   │             ││
│  │       │                     │  │  │  ┌────────┐  │             ││
│  │       ▼                     │  │  │  │ BM25   │  │             ││
│  │  ┌──────────┐               │  │  │  ├────────┤  │             ││
│  │  │ Embedder │ OpenAI API    │  │  │  │ FAISS  │  │             ││
│  │  │ (batch)  │               │  │  │  ├────────┤  │             ││
│  │  └────┬─────┘               │  │  │  │  RRF   │  │             ││
│  │       │                     │  │  │  │ Fusion │  │             ││
│  │       ▼                     │  │  │  └────────┘  │             ││
│  │  ┌──────────┐               │  │  └──────┬───────┘             ││
│  │  │ Session  │ In-Memory     │  │         │                      ││
│  │  │ Store    │ (FAISS+BM25)  │  │         ▼                      ││
│  │  └──────────┘               │  │  ┌──────────────┐             ││
│  │                             │  │  │ Context +    │             ││
│  └─────────────────────────────┘  │  │ Prompt Build │             ││
│                                   │  └──────┬───────┘             ││
│                                   │         │                      ││
│                                   │         ▼                      ││
│                                   │  ┌──────────────┐             ││
│                                   │  │ GPT-4o       │             ││
│                                   │  │ (Streaming)  │             ││
│                                   │  │ Low-temp 0.1 │             ││
│                                   │  └──────┬───────┘             ││
│                                   │         │ SSE                  ││
│                                   │         ▼                      ││
│                                   │  Token-by-token               ││
│                                   │  Response to UI               ││
│                                   └────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────────┘
```

## Component Details

### PDF Parser (`pdf_parser/`)
- **parser.py**: Uses `pdfplumber` to extract text page-by-page, handling academic PDF formatting. Includes text cleaning to normalize whitespace and remove artifacts.
- **chunker.py**: Splits pages into semantic chunks using paragraph boundaries with configurable overlap (default 512 chars, 64 overlap). Each chunk carries source metadata (filename, page number) for citation grounding.

### Embeddings (`embeddings/`)
- **embedder.py**: Wraps OpenAI's `text-embedding-3-small` model (1536 dimensions). Supports batch embedding for document ingestion and single-query embedding for retrieval.

### Retriever (`retriever/`)
- **bm25_retriever.py**: BM25Okapi keyword search over tokenized chunks for lexical matching.
- **vector_retriever.py**: FAISS `IndexFlatIP` for cosine similarity search over L2-normalized embeddings.
- **hybrid_retriever.py**: Combines BM25 and vector results using **Reciprocal Rank Fusion (RRF)** with formula `score = Σ 1/(k + rank)`, k=60.

### RAG Pipeline (`rag_pipeline/`)
- **prompts.py**: Strict system prompt enforcing no-hallucination policy. The LLM is instructed to respond "Not found in the provided papers." when context is insufficient.
- **pipeline.py**: Orchestrates embed → retrieve → generate with streaming token output via async generator.

### API (`api/`)
- **main.py**: FastAPI with `POST /api/upload`, `POST /api/query` (SSE streaming), and `GET /api/health`.
- **session.py**: In-memory session manager with UUID-based IDs and automatic TTL-based cleanup.

### Frontend (`frontend/`)
- Single-page chat application with dark-mode glassmorphism design.
- Drag-and-drop PDF upload with animated progress stages.
- Real-time SSE streaming of LLM responses with typing indicators.
- Source citation tags displayed below each response.

## Data Flow

1. **Upload**: PDF → pdfplumber extraction → paragraph chunking → OpenAI embedding → FAISS index + BM25 index → Session store
2. **Query**: Question → OpenAI embedding → Hybrid search (BM25 + FAISS + RRF) → Top-K context → GPT-4o streaming → SSE → UI

## Hallucination Prevention

- Temperature set to 0.1 for maximum factual accuracy
- System prompt explicitly forbids fabricating equations or methodology steps
- "Not found in the provided papers." fallback for unanswerable questions
- Citation metadata (source file + page number) tracked for every retrieved chunk
