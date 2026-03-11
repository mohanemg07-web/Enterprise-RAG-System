# 🔍 PaperQuery – Enterprise RAG for Research Papers

**PaperQuery** is a production-grade Retrieval Augmented Generation (RAG) system that lets you upload academic research papers (PDF) and query them through an intelligent chatbot interface. It uses hybrid retrieval (BM25 + vector search) with strict hallucination prevention to deliver accurate, citation-grounded answers.

---

## ✨ Features

- **📄 PDF Processing** – Robust text extraction from academic PDFs using pdfplumber
- **🔎 Hybrid Retrieval** – BM25 keyword search + FAISS vector similarity with Reciprocal Rank Fusion (RRF)
- **🤖 GPT-4o Integration** – Streaming responses with real-time token delivery via Server-Sent Events
- **🛡️ No Hallucination** – Strict grounding policy; responds "Not found in the provided papers." for unanswerable queries
- **📑 Citation Tracking** – Source document and page number metadata for every retrieved chunk
- **⚡ Sub-2s Latency** – Optimized retrieval pipeline for fast responses
- **💬 Chat Interface** – Premium dark-mode UI with drag-and-drop upload and streaming answers
- **🔒 Session Isolation** – Independent sessions for multiple concurrent users

---

## 🏗️ Architecture

```
User → Chat UI → FastAPI Backend
                    ├── /upload → PDF Parser → Chunker → Embedder → Session Store
                    └── /query  → Embedder → Hybrid Retriever (BM25 + FAISS + RRF)
                                                   ↓
                                            Context Assembly
                                                   ↓
                                            GPT-4o (Streaming SSE) → User
```

See [docs/architecture.md](docs/architecture.md) for the full architecture documentation.

---

## 📂 Project Structure

```
├── api/                    # FastAPI application
│   ├── main.py             # API endpoints (upload, query, health)
│   └── session.py          # Session management
├── pdf_parser/             # PDF processing
│   ├── parser.py           # Text extraction (pdfplumber)
│   └── chunker.py          # Semantic chunking with overlap
├── embeddings/             # Embedding generation
│   └── embedder.py         # OpenAI embedding wrapper
├── retriever/              # Retrieval engines
│   ├── bm25_retriever.py   # BM25 keyword retriever
│   ├── vector_retriever.py # FAISS vector retriever
│   └── hybrid_retriever.py # Hybrid RRF fusion
├── rag_pipeline/           # RAG orchestration
│   ├── pipeline.py         # Full pipeline (embed → retrieve → generate)
│   └── prompts.py          # System & context prompts
├── frontend/               # Chat UI
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── utils/                  # Utilities
│   └── config.py           # Configuration
├── docs/                   # Documentation
│   └── architecture.md
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- OpenAI API key

### 1. Clone & Install

```bash
git clone https://github.com/your-username/paperquery.git
cd paperquery

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

### 2. Configure Environment

```bash
copy .env.example .env
# Edit .env and add your OpenAI API key
```

### 3. Run the Server

```bash
python -m api.main
```

Open **http://localhost:8000** in your browser.

---

## 💡 Usage

1. **Upload** – Drag and drop a research paper PDF (or click to browse)
2. **Wait** – The system extracts text, creates semantic chunks, and builds the retrieval index
3. **Ask** – Type questions about the paper in the chat input
4. **Get Answers** – Receive streaming, citation-grounded responses

### Example Queries

- *"What is the main contribution of this paper?"*
- *"What datasets were used for evaluation?"*
- *"What are the key results from Table 2?"*
- *"Explain the proposed algorithm's time complexity."*

---

## ⚙️ Configuration

All settings can be configured via environment variables (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | Your OpenAI API key (required) |
| `LLM_MODEL` | `gpt-4o` | LLM model for generation |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `CHUNK_SIZE` | `512` | Max characters per chunk |
| `CHUNK_OVERLAP` | `64` | Overlap between chunks |
| `TOP_K` | `5` | Number of chunks to retrieve |
| `SESSION_TTL_MINUTES` | `30` | Session expiry time |

---

## 🌐 Deployment

### Render

1. Push code to GitHub
2. Create a new **Web Service** on [Render](https://render.com)
3. Set the **Build Command**: `pip install -r requirements.txt`
4. Set the **Start Command**: `python -m api.main`
5. Add environment variable: `OPENAI_API_KEY`

### Railway

1. Connect your GitHub repo on [Railway](https://railway.app)
2. Set environment variables in the dashboard
3. Deploy – Railway auto-detects the Python app

---

## 🔑 Key Technical Highlights

| Area | Implementation |
|------|---------------|
| **Retrieval** | Hybrid BM25 + FAISS with RRF fusion |
| **Embedding** | OpenAI `text-embedding-3-small` (1536-dim) |
| **Generation** | GPT-4o with temperature 0.1 |
| **Streaming** | Server-Sent Events (SSE) via FastAPI |
| **Hallucination Guard** | Strict system prompt + "Not found" fallback |
| **PDF Parsing** | pdfplumber with semantic chunking |
| **Session Mgmt** | In-memory with UUID + TTL auto-cleanup |

---

## 📜 License

MIT License – see [LICENSE](LICENSE) for details.
