# FinBase AI Customer Support Assistant

**ARTH Hiring Assignment — Python Full Stack Developer (AI/ML & RAG)**

FinBase AI is a Retrieval-Augmented Generation (RAG) customer support application built for FinTech policy Q&A. Every response is grounded strictly in six supplied official FinBase knowledge-base PDFs, backed by deterministic source citations, financial table preservation, conversation follow-up resolution, and strict abstention gates when information is missing or out of scope.

---

## 1. Project Overview & Problem Statement

Standard LLM chatbots cannot be trusted for financial customer support because parametric pretrained knowledge often hallucinates interest rates, omits GST or lock-in clauses, or confuses calendar days with business days.

**FinBase AI** solves this by decoupling offline document indexing from real-time customer queries:
- Retrieves relevant policy passages and structured financial tables from a persistent **ChromaDB** vector store using local **all-MiniLM-L6-v2** embeddings and hybrid lexical re-ranking.
- Enforces strict grounding prompts and pre-generation relevance + product-coverage gates via **Google Gemini** (`google-genai` SDK).
- Returns verified citations (`filename`, `page`, `section`, `policy_reference`, `effective_date`, `excerpt`) constructed strictly by the backend — never invented by the LLM.

---

## 2. Key Features

- **Six-Document Financial Ingestion**: Parses `sample_1.pdf` through `sample_6.pdf` (151 pages total) with SHA-256 change tracking and zero duplicate indexing.
- **Currency & Table Fidelity**: Repairs PDF `ZapfDingbats`-encoded Rupee glyphs (`I1,000` -> `₹1,000`) via font-span inspection, merges cross-page split tables, and serializes rows with column headers bound to every value.
- **Section-Aware & FAQ-Atomic Chunking**: Keeps tables row-grouped, keeps FAQ Q&A pairs intact, preserves metadata, and computes canonical signatures to suppress cloned template repeats during retrieval.
- **Hybrid Retrieval + Canonical Deduplication**: Combines normalized cosine similarity (`0.78`) with a pre-tokenized lexical matcher (`0.22`) and deduplicates repetitive FAQ clones so authoritative policy sections surface reliably.
- **Hallucination Prevention & Abstention**: Dual relevance threshold (`MIN_RELEVANCE_SCORE=0.52`) + product-coverage verification + strict grounded Gemini prompt + citation suppression on abstained answers.
- **Conversation Memory**: Bounded multi-turn session history with context-aware follow-up query rewriting.
- **FinTech Customer Support UI**: Responsive React + Tailwind CSS dashboard featuring domain filters, suggested financial queries, expandable source citation cards, and a live Knowledge Base & Evaluation inspector.
- **Reproducible Evaluation Suite**: 29-question benchmark (`backend/app/evaluation/test_questions.json`) measuring `Precision@K`, `Recall@K`, `MRR`, `Section Hit Rate`, `Abstention Gate Accuracy`, and latency across 4 retrieval configurations.

---

## 3. Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Backend API** | Python 3.11+ (tested on 3.14.2), FastAPI, Pydantic v2, Uvicorn | REST API, validation, CORS, lifespan & error handling |
| **Document Processing** | PyMuPDF (`pymupdf`), `pdfplumber` (fallback), `langchain-text-splitters` | Page/span extraction, cross-page tables, section-aware chunking |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) | Local 384-dim L2-normalized dense vectors (zero embedding API cost) |
| **Vector Store** | ChromaDB (`PersistentClient`, cosine HNSW) | Persistent local vector index with SHA-256 manifest |
| **LLM Integration** | Official `google-genai` SDK (`gemini-3.5-flash-lite`, configurable) | Grounded response generation with configurable provider abstraction |
| **Frontend** | React 18, Vite 6, Tailwind CSS v4, Lucide React, Axios | FinTech SaaS UI with expandable citations & session management |
| **Testing** | Pytest, FastAPI TestClient / HTTPX, Vitest, React Testing Library | Unit, integration, API, and UI verification |
| **Deployment** | Render (`render.yaml`) & Vercel (`frontend/vercel.json`) | Production backend & frontend hosting configuration |

---

## 4. System Architecture

See [docs/architecture.md](docs/architecture.md) and [docs/architecture.mmd](docs/architecture.mmd) for full details.

```mermaid
flowchart TB
    subgraph Offline["1. Offline Document Ingestion Pipeline"]
        PDFs["6 FinBase Source PDFs<br/>(sample_1..sample_6.pdf)"] --> Loader["PyMuPDF Document Loader<br/>(Span Font Inspection + Page Tracking)"]
        Loader --> Tables["Table Extractor<br/>(PyMuPDF + pdfplumber Fallback + Cross-Page Headers)"]
        Loader --> Prep["Preprocessing<br/>(ZapfDingbats Rupee Repair, TOC Strip, SHA-256 Hash)"]
        Tables --> Chunk["Section-Aware Chunker<br/>(700 chars / 100 overlap, Atomic FAQs & Tables)"]
        Prep --> Chunk
        Chunk --> Embed["Sentence Transformers<br/>(all-MiniLM-L6-v2, L2 Normalized)"]
        Embed --> Chroma[("ChromaDB Vector Store<br/>(Cosine HNSW + Hash Manifest)")]
    end

    subgraph Online["2. Real-Time Query & Grounded RAG Pipeline"]
        UI["React + Vite + Tailwind UI<br/>(FinBase Customer Support Desk)"] -->|POST /api/chat| API["FastAPI Backend<br/>(Pydantic Validation + CORS + Error Handlers)"]
        API --> Memory["Conversation Memory<br/>(Bounded History + Follow-Up Query Rewriting)"]
        Memory --> Retriever["Hybrid Retriever<br/>(Dense Cosine + Pre-Tokenized Lexical + Dedup)"]
        Chroma --> Retriever
        Retriever --> Gate{"Relevance & Product<br/>Coverage Gate"}
        Gate -->|Insufficient Context| Fallback["Safe Abstention Response<br/>(grounded: false, sources: empty)"]
        Gate -->|Sufficient Context| Context["Grounded Context Builder<br/>(Source + Page + Policy Code Tags)"]
        Context --> LLM["Configurable LLM Service<br/>(Google Gemini SDK, temp=0.1, strict rules)"]
        LLM --> CiteCheck{"LLM Abstained?"}
        CiteCheck -->|Yes| Fallback
        CiteCheck -->|No| Citations["Backend Citation Mapper<br/>(Exact PDF, Page, Section, Policy Ref, Excerpt)"]
        Citations --> Response["Structured JSON Response"]
        Fallback --> Response
        Response --> UI
    end
```

---

## 5. Dataset Details (Single Source of Truth)

| Filename | Category | Document Code | Effective Date | Pages | Indexed Chunks |
|---|---|---|---|---:|---:|
| `sample_1.pdf` | Fixed Deposits & Wealth | `FB-POL-FDW-2026-V3` | October 1, 2026 | 25 | 159 |
| `sample_2.pdf` | UPI & Payments | `FB-SOP-PAY-2026-V4` | October 1, 2026 | 25 | 162 |
| `sample_3.pdf` | Credit Cards | `FB-POL-CC-2026-V5` | October 1, 2026 | 26 | 167 |
| `sample_4.pdf` | Savings Accounts | `FB-POL-SAV-2026-V3` | October 1, 2026 | 25 | 163 |
| `sample_5.pdf` | Personal Loans | `FB-POL-PL-2026-V4` | October 1, 2026 | 26 | 164 |
| `sample_6.pdf` | KYC & Security | `FB-POL-KYC-SEC-2026-V5` | October 1, 2026 | 25 | 155 |
| **Total** | **6 Financial Domains** | — | **October 1, 2026** | **152** | **970** |

---

## 6. RAG Pipeline Deep Dive

- **Document Ingestion & Preprocessing**: `backend/app/services/document_loader.py` and `preprocessing.py` detect `ZapfDingbats` currency glyphs (`121 + 49 + 145 + 235 + 88 + 48 = 686` exact `₹` markers across the 6 PDFs), remove TOC anchor clutter, and preserve percentages, GST clauses, effective dates, and business-day vs calendar-day distinctions.
- **Table Extraction**: `table_extractor.py` runs PyMuPDF `find_tables()` with `pdfplumber` fallback, propagates column headers across page splits, and formats rows as `Header: Value` records so numbers are never detached from column headings.
- **Chunking Approach**: `chunking.py` preserves structured tables and FAQ items atomically while splitting narrative clauses using `RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)`.
- **Embedding & Vector Storage**: `embeddings.py` loads `all-MiniLM-L6-v2` once per process. `vector_store.py` persists chunks into ChromaDB using cosine distance (`hnsw:space="cosine"`) alongside `ingestion_manifest.json` for hash-verified incremental indexing (`0.25s` when unchanged).
- **Retrieval & Grounding**: `retriever.py` fetches `fetch_k=24` candidates, merges pre-tokenized lexical matches, deduplicates cloned FAQ signatures, verifies explicit product coverage, and formats context for `llm_service.py` (`GeminiLLMProvider` via `google-genai`, `temperature=0.1`). `citation_service.py` maps citations solely from retrieved chunk metadata.

---

## 7. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service readiness, indexed documents/chunks count, and LLM key status |
| `POST` | `/api/chat` | Grounded RAG query with optional `conversation_id`, `category_filter`, and `top_k` |
| `POST` | `/api/chat/reset` | Clear session conversation history for a `conversation_id` |
| `GET` | `/api/documents` | Metadata and chunk counts for all 6 FinBase PDFs |
| `GET` | `/api/evaluation` | Fetch the latest saved RAG evaluation report JSON |
| `POST` | `/api/evaluation/run` | Re-run retrieval (and optional LLM) evaluation benchmark |
| `POST` | `/api/ingest` | Incremental or forced re-indexing (protected via `X-Admin-Token` header) |

Interactive OpenAPI documentation is automatically served at `http://localhost:8000/docs`.

---

## 8. Project Structure

```text
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── config.py
│   │   ├── dependencies.py
│   │   ├── routes/          # chat.py, health.py, documents.py, evaluation.py
│   │   ├── services/        # document_loader, preprocessing, table_extractor, chunking,
│   │   │                    # embeddings, vector_store, retriever, llm_service,
│   │   │                    # citation_service, conversation_service, rag_pipeline
│   │   ├── schemas/         # chat_schema.py, response_schema.py
│   │   └── evaluation/      # test_questions.json, metrics.py, evaluate.py, evaluation_report.json
│   ├── data/                # sample_1.pdf .. sample_6.pdf
│   ├── vector_store/        # Persistent ChromaDB storage & ingestion_manifest.json
│   ├── scripts/             # ingest.py, inspect_documents.py
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── components/      # Header, Sidebar, ChatWindow, ChatMessage, ChatInput,
│   │   │                    # SourceReferences, SuggestedQuestions, LoadingIndicator, ErrorMessage
│   │   ├── pages/           # Home.jsx
│   │   ├── services/        # api.js
│   │   ├── hooks/           # useChat.js
│   │   └── __tests__/       # App.test.jsx
│   ├── package.json
│   ├── vercel.json
│   └── .env.example
├── tests/                   # Backend pytest suite (7 test modules)
├── docs/                    # PRD.md, TRD.md, APP_FLOW.md, UI_UX_BRIEF.md, BACKEND_SCHEMA.md,
│                            # IMPLEMENTATION_PLAN.md, architecture.md, architecture.mmd, evaluation.md, demo-script.md
├── render.yaml
├── .gitignore
└── README.md
```

---

## 9. Installation & Local Execution

### Prerequisites
- Python 3.11+
- Node.js 20+ & npm
- A Google Gemini API key (`GEMINI_API_KEY`) for live LLM generation

### A. Backend Setup

```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Edit backend/.env and set GEMINI_API_KEY=your_real_gemini_api_key
```

#### Inspect & Ingest Documents (Standalone Offline Pipeline)

```bash
# Inspect PDF extraction, tables, ₹ symbol count, and chunk distribution
python scripts/inspect_documents.py

# Build persistent ChromaDB index (skips unchanged PDFs on subsequent runs)
python scripts/ingest.py
```

#### Start the FastAPI Server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### B. Frontend Setup

```bash
cd frontend
npm install
cp .env.example .env
# Verify VITE_API_BASE_URL=http://localhost:8000
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## 10. Environment Variables

### Backend (`backend/.env`)
| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | `""` | **Required for live answers.** Official Gemini API key |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Configurable Gemini model ID |
| `LLM_PROVIDER` | `gemini` | Configurable LLM provider identifier |
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2` | Local Sentence Transformers embedding model |
| `CHUNK_SIZE` | `700` | Target character chunk size |
| `CHUNK_OVERLAP` | `100` | Character overlap between narrative sub-chunks |
| `TOP_K` | `4` | Number of deduplicated chunks returned per query |
| `MIN_RELEVANCE_SCORE` | `0.52` | Minimum hybrid relevance threshold for answering |
| `AUTO_INGEST_ON_STARTUP` | `true` | Automatically builds ChromaDB on startup if empty (useful for ephemeral hosts) |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated allowed frontend origins |
| `ADMIN_INGEST_TOKEN` | `""` | Protects `POST /api/ingest` via `X-Admin-Token` in production |

### Frontend (`frontend/.env`)
| Variable | Default | Description |
|---|---|---|
| `VITE_API_BASE_URL` | `http://localhost:8000` | FastAPI backend base URL |

---

## 11. Evaluation Results & Testing

Run the reproducible evaluation benchmark:

```bash
# Retrieval & configuration comparison (no API key required)
python backend/app/evaluation/evaluate.py

# Full retrieval + live Gemini answer evaluation (requires GEMINI_API_KEY)
python backend/app/evaluation/evaluate.py --with-llm
```

### Measured Retrieval Benchmark (`29` Questions: `25` Answerable + `4` Unanswerable)

| Configuration | Precision@K | Recall@K | MRR | Section Hit Rate | Abstention Gate Accuracy | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|
| `dense_only_top4_no_dedup` | 0.970 | 1.000 | 1.000 | 0.960 | 0.931 | 25.53 ms |
| `dense_dedup_top4` | 0.880 | 1.000 | 1.000 | 0.960 | 0.9655 | 25.58 ms |
| **`hybrid_dedup_top4_default`** | **0.880** | **1.000** | **1.000** | **1.000** | **1.000** | **48.39 ms** |
| `hybrid_dedup_top6` | 0.8253 | 1.000 | 1.000 | 1.000 | 1.000 | 42.03 ms |

See [docs/evaluation.md](docs/evaluation.md) for full methodology, metric breakdowns, and why deduplication intentionally trades cloned-FAQ precision for 100% Section Hit Rate.

### Running Tests

```bash
# Backend test suite (verified: 20 passed)
backend/.venv/Scripts/python.exe -m pytest tests -v

# Frontend test suite & production build (verified: 4 passed, dist/ built)
cd frontend && npm test && npm run build
```

---

## 12. Deployment Guide (Render + Vercel)

### Backend on Render (`render.yaml`)
1. Connect your GitHub repository to Render as a **Blueprint** or **Web Service** with `Root Directory = backend`.
2. Render runs:
   - **Build Command**: `pip install -r requirements.txt && python scripts/ingest.py`
   - **Start Command**: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path**: `/health`
3. Set secrets in the Render Dashboard:
   - `GEMINI_API_KEY`: Your Gemini API key
   - `CORS_ORIGINS`: Your Vercel frontend URL (e.g., `https://finbase-ai.vercel.app`)
   - `ADMIN_INGEST_TOKEN`: Auto-generated or strong admin secret
4. **Vector Store Persistence Note**: Render's Free tier uses an ephemeral filesystem across restarts. This project handles that safely via `AUTO_INGEST_ON_STARTUP=true` in `app/main.py`, which automatically rebuilds ChromaDB from `backend/data/*.pdf` whenever the container boots with an empty store. On a paid Render plan, attach a Persistent Disk mounted at `/var/data/vector_store` and set `VECTOR_STORE_DIR=/var/data/vector_store`.

### Frontend on Vercel (`frontend/vercel.json`)
1. Import the repository in Vercel with **Root Directory** set to `frontend`.
2. Framework preset: **Vite** (`npm run build`, output `dist`).
3. Add Environment Variable:
   - `VITE_API_BASE_URL` = your live Render backend URL (`https://<your-service>.onrender.com`).
4. Deploy and update `CORS_ORIGINS` on Render to include the live Vercel URL.

---

## 13. Limitations & Future Improvements

- **Known Limitations**:
  - End-to-end LLM evaluation metrics require configuring `GEMINI_API_KEY` (`answer_evaluation_status` reports `skipped_retrieval_only` without a key).
  - Conversation history uses bounded in-memory storage per process rather than distributed Redis storage.
  - Two table cells in the original source PDFs (`sample_4.pdf` row `SAV-OPS-403`: `₹5,00,0` and `sample_5.pdf` Section 21: `₹1,00,0`) contain formatting typos in the source PDFs themselves; FinBase preserves exact source digits rather than guessing.
- **Future Improvements**:
  - Cross-encoder reranker (`BAAI/bge-reranker-base`) for multi-hop financial policy synthesis.
  - Redis-backed session memory for multi-worker horizontal scaling.
  - Token-by-token SSE streaming responses and automated CI evaluation runs with Gemini.

---

## 14. 5-Minute Presentation Script

See [docs/demo-script.md](docs/demo-script.md) for the complete timed presentation script, live demo questions, and interview Q&A guide.
