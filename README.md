# FinBase AI Customer Support Assistant

**ARTH Hiring Assignment — Python Full Stack Developer (AI/ML & RAG)**

FinBase AI is a Retrieval-Augmented Generation (RAG) customer support application built for FinTech policy Q&A. Every response is grounded strictly in six supplied official FinBase knowledge-base PDFs, backed by deterministic source citations, financial table preservation, conversation follow-up resolution, and strict abstention gates when information is missing or out of scope.

### Live Deployed Application

- **Frontend (Vercel):** https://finbase-ai-support-sigma.vercel.app
- **Backend API (Render):** https://finbase-rag-api.onrender.com
- **Health Check:** https://finbase-rag-api.onrender.com/health
- **API Docs (Swagger UI):** https://finbase-rag-api.onrender.com/docs

> **Render Free Tier Note:** On Render's Free tier (`512 MB` RAM), inactive instances spin down after ~15 minutes. After spin-down, the initial wake-up and first lazy-loaded embedding query take ~`50–60s`; subsequent warm queries respond in ~`0.2s–3.6s`.

---

## 1. Project Overview & Problem Statement

Standard LLM chatbots cannot be trusted for financial customer support because parametric pretrained knowledge often hallucinates interest rates, omits GST or lock-in clauses, or confuses calendar days with business days.

**FinBase AI** solves this by decoupling offline document indexing from real-time customer queries:
- Retrieves relevant policy passages and structured financial tables from a persistent **ChromaDB** vector store using local **all-MiniLM-L6-v2** embeddings and hybrid lexical re-ranking.
- Enforces strict grounding prompts and pre-generation relevance + product-coverage gates via **Google Gemini** (`google-genai` SDK).
- Returns verified citations (`filename`, `page`, `section`, `policy_reference`, `effective_date`, `excerpt`) constructed strictly by the backend — never invented by the LLM.

---

## 2. Key Features

- **Six-Document Financial Ingestion**: Parses `sample_1.pdf` through `sample_6.pdf` (152 pages total) with SHA-256 + `v2` schema version tracking and zero duplicate indexing.
- **Currency & Table Fidelity**: Repairs PDF `ZapfDingbats`-encoded Rupee glyphs (`I1,000` -> `₹1,000`) via font-span inspection, merges cross-page split tables, serializes rows with column headers bound to every value, and injects preceding section introduction context (`Context: ...`) into table chunks.
- **Section-Aware & FAQ-Atomic Chunking**: Keeps tables row-grouped, keeps FAQ Q&A pairs intact, preserves metadata, and computes canonical signatures to suppress cloned template repeats during retrieval (`1,059` chunks at `700/100`).
- **Hybrid Exact-Cosine + Okapi BM25 Retrieval**: Combines normalized exact cosine similarity (`0.72`) with corpus-wide Okapi BM25 (`0.28` + corroboration boost), expands abbreviations & FinTech synonyms (`FD`, `OVD`, `MAD`, `stolen`/`stop card -> freeze/block`), and deduplicates cloned FAQs across `TOP_K=6`.
- **Security Hardening & Resilience**: Enforces constant-time `X-Admin-Token` auth on both `POST /api/ingest` and `POST /api/evaluation/run`, proxy-safe sliding-window rate limiting on `POST /api/chat` (`20 req/60s` + `Retry-After`), and Gemini `429`/`503` bounded exponential backoff with jitter.
- **Hallucination Prevention & Abstention**: Dual relevance threshold (`MIN_RELEVANCE_SCORE=0.52`) + product-coverage verification + strict grounded Gemini prompt + citation suppression on abstained answers.
- **Conversation Memory**: Bounded multi-turn session history with context-aware follow-up query rewriting.
- **FinTech Customer Support UI**: Responsive React + Tailwind CSS dashboard featuring domain filters, suggested financial queries, expandable source citation cards, and a live Knowledge Base & Evaluation inspector.
- **Reproducible Evaluation Suite**: 29-question benchmark (`backend/app/evaluation/test_questions.json`) plus repeatable multi-trial `A/B/C/D` experiment runner (`run_phase4_experiment.py`) saving independent per-configuration JSON reports under `backend/app/evaluation/experiments/`, separating retrieval-only metrics from live LLM quality and API retry/429/503 telemetry.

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
    subgraph Offline["1. Offline Document Ingestion Pipeline (v2)"]
        PDFs["6 FinBase Source PDFs<br/>(sample_1..sample_6.pdf)"] --> Loader["PyMuPDF Document Loader<br/>(Span Font Inspection + Page Tracking)"]
        Loader --> Tables["Table Extractor<br/>(PyMuPDF + pdfplumber Fallback + Cross-Page Headers)"]
        Loader --> Prep["Preprocessing<br/>(ZapfDingbats Rupee Repair, TOC Strip, SHA-256 Hash)"]
        Tables --> Chunk["Section-Aware Chunker<br/>(700/100 Split + Section Intro on Tables + Atomic FAQs)"]
        Prep --> Chunk
        Chunk --> Embed["Sentence Transformers<br/>(all-MiniLM-L6-v2, L2 Normalized)"]
        Embed --> Chroma[("ChromaDB Vector Store<br/>(Cosine HNSW + v2 Manifest, 1059 Chunks)")]
    end

    subgraph Online["2. Hardened Query, Security & Grounded RAG Pipeline"]
        UI["React + Vite + Tailwind UI<br/>(FinBase Support Desk + Auto-Resize Input)"] -->|POST /api/chat| Security["Security Layer<br/>(Sliding-Window Rate Limit + Trusted Proxy IP + X-Admin-Token)"]
        Security --> Memory["Conversation Memory<br/>(Bounded History + Follow-Up Query Rewriting)"]
        Memory --> Retriever["Hybrid BM25 Retriever (Top-K=6)<br/>(0.72 Exact Cosine + 0.28 Okapi BM25 + Synonyms + Dedup)"]
        Chroma --> Retriever
        Retriever --> Gate{"Relevance (0.52) &<br/>Product Coverage Gate"}
        Gate -->|Insufficient Context| Fallback["Safe Abstention Response<br/>(grounded: false, sources: empty)"]
        Gate -->|Sufficient Context| Context["Grounded Context Builder<br/>(XML Isolation + Source/Page/Policy Tags)"]
        Context --> LLM["Configurable Gemini Provider<br/>(gemini-3.5-flash-lite, 429/503 Jitter Backoff)"]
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

| Filename | Category | Document Code | Effective Date | Pages | Indexed Chunks (`v2`) |
|---|---|---|---|---:|---:|
| `sample_1.pdf` | Fixed Deposits & Wealth | `FB-POL-FDW-2026-V3` | October 1, 2026 | 25 | 174 |
| `sample_2.pdf` | UPI & Payments | `FB-SOP-PAY-2026-V4` | October 1, 2026 | 25 | 177 |
| `sample_3.pdf` | Credit Cards | `FB-POL-CC-2026-V5` | October 1, 2026 | 26 | 182 |
| `sample_4.pdf` | Savings Accounts | `FB-POL-SAV-2026-V3` | October 1, 2026 | 25 | 179 |
| `sample_5.pdf` | Personal Loans | `FB-POL-PL-2026-V4` | October 1, 2026 | 26 | 179 |
| `sample_6.pdf` | KYC & Security | `FB-POL-KYC-SEC-2026-V5` | October 1, 2026 | 25 | 168 |
| **Total** | **6 Financial Domains** | — | **October 1, 2026** | **152** | **1,059** |

---

## 6. RAG Pipeline Deep Dive

- **Document Ingestion & Preprocessing**: `backend/app/services/document_loader.py` and `preprocessing.py` detect `ZapfDingbats` currency glyphs across the 6 PDFs, remove TOC anchor clutter, and preserve percentages, GST clauses, effective dates, and business-day vs calendar-day distinctions.
- **Table Extraction**: `table_extractor.py` runs PyMuPDF `find_tables()` with `pdfplumber` fallback, propagates column headers across page splits, and formats rows as `Header: Value` records so numbers are never detached from column headings.
- **Chunking Approach**: `chunking.py` attaches section introductory context (`Context: ...`) to structured tables, keeps FAQ items atomic, and splits narrative clauses via `RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)`.
- **Embedding & Vector Storage**: `embeddings.py` loads `all-MiniLM-L6-v2` once per process. `vector_store.py` persists `1,059` chunks into ChromaDB (`hnsw:space="cosine"`) alongside `ingestion_manifest.json` tracking `index_version: "2"` (`INDEX_SCHEMA_VERSION = "2"`), file hashes, and chunk parameters (`chunk_size=700`, `chunk_overlap=100`).
- **Retrieval & Grounding**: `retriever.py` combines exact normalized cosine similarity (`0.72`) and corpus Okapi BM25 (`0.28`), expands banking acronyms and emergency synonyms, deduplicates cloned FAQ signatures, verifies explicit product coverage, and calls `llm_service.py` (`gemini-3.5-flash-lite`, `temperature=0.1`, bounded `429`/`503` backoff with jitter). `citation_service.py` maps citations solely from retrieved chunk metadata.

---

## 7. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service readiness, indexed documents/chunks count, and LLM key status |
| `POST` | `/api/chat` | Rate-limited grounded RAG query (`20 req / 60s / IP` default, `HTTP 429` + `Retry-After`) |
| `POST` | `/api/chat/reset` | Clear session conversation history for a `conversation_id` |
| `GET` | `/api/documents` | Metadata and chunk counts for all 6 FinBase PDFs |
| `GET` | `/api/evaluation` | Fetch the latest saved RAG evaluation report JSON |
| `POST` | `/api/evaluation/run` | Re-run retrieval/LLM evaluation benchmark (protected via constant-time `X-Admin-Token`) |
| `POST` | `/api/ingest` | Incremental or forced re-indexing (protected via constant-time `X-Admin-Token`) |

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
│   │   └── evaluation/      # test_questions.json, metrics.py, evaluate.py, run_phase4_experiment.py,
│   │                        # evaluation_report.json, experiments/config_*.json & summary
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
├── tests/                   # Backend pytest suite (39 tests)
├── pyproject.toml           # Pytest & Ruff lint configuration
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
| `TOP_K` | `6` | Number of deduplicated chunks returned per query |
| `MIN_RELEVANCE_SCORE` | `0.52` | Minimum hybrid relevance threshold for answering |
| `LLM_MAX_RETRIES` | `3` | Maximum exponential backoff retries for `429` / `503` Gemini spikes |
| `CHAT_RATE_LIMIT_ENABLED` | `true` | Enable per-client sliding-window rate limiting on `POST /api/chat` |
| `CHAT_RATE_LIMIT_REQUESTS` | `20` | Max requests per IP per window on `POST /api/chat` |
| `CHAT_RATE_LIMIT_WINDOW_SECONDS` | `60` | Sliding window size in seconds for chat rate limiting |
| `TRUST_PROXY_HEADERS` | `false` | Trust `X-Forwarded-For`/`X-Real-IP` only from `TRUSTED_PROXY_CIDRS` |
| `AUTO_INGEST_ON_STARTUP` | `true` | Automatically builds ChromaDB on startup if empty (useful for ephemeral hosts) |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated allowed frontend origins |
| `ADMIN_INGEST_TOKEN` | `""` | Protects `POST /api/ingest` and `POST /api/evaluation/run` via `X-Admin-Token` |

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

# Full retrieval + live Gemini answer evaluation (requires GEMINI_API_KEY; paced to respect 15 RPM)
python backend/app/evaluation/evaluate.py --with-llm --delay-seconds 4.5

# Controlled repeatable A/B/C/D sweep (saves independent JSON files under backend/app/evaluation/experiments/)
python backend/app/evaluation/run_phase4_experiment.py --base-trials 2 --max-trials 3 --delay-seconds 4.5
```

### Measured Benchmark Results (`29` Questions: `25` Answerable + `4` Unanswerable, Config D: `700/100`, `Top-K=6`)

1. **Completed Config D Benchmark (`backend/app/evaluation/evaluation_report.json`, prior to Free Tier daily quota exhaustion)**:
   - **Indexed Corpus (`"index_version": "2"`)**: `1,059` chunks across `6` PDFs (`174, 177, 182, 179, 179, 168`).
   - **Retrieval (`Top-K=6`, Okapi BM25 Hybrid)**: `Precision@6 = 0.872` · `Recall@6 = 1.000` · `MRR = 1.000` · `NDCG@6 = 0.9773` · `Context Precision = 0.9813` · `Context Recall = 0.9867` · `Section Hit Rate = 1.000` · `Abstention Gate = 1.000` · `Irrelevant Context Rate = 0.1338`.
   - **Live Gemini (`gemini-3.5-flash-lite`, `completed`)**: `Answer Correctness = 0.8705` · `Groundedness = 1.000` · `Citation Accuracy = 1.000` · `Completeness = 0.9272` · `Abstention Accuracy = 1.000` · `Hallucination Rate = 0.0%` (`58.28 ms` avg retrieval · `1389.53 ms` avg total latency).

2. **Repeatable `3`-Trial Controlled `A/B/C/D` Comparison (`backend/app/evaluation/experiments/phase4_comparison_summary.json`)**:

| Config (`3` Trials Each) | Chunks | P@K | R@K | Context Recall | Irrel Context Rate | Ans Correct (`mean ± std`) | Grounded | Citation Acc (`mean`) | Extraneous Cit Rate | Ok / Fail / Retries |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **A (`500 / K=4`)** | 1,268 | **0.940** | 0.980 | 0.9533 | **6.00%** | `0.8187 ± 0.0162` | **1.000** | `0.9425` | 8.0% | `75 / 0 / 1` |
| **B (`500 / K=6`)** | 1,268 | 0.8787 | 0.980 | 0.9667 | 12.33% | **`0.8533 ± 0.0022`** | **1.000** | `0.9655` | 8.0% | `75 / 0 / 0` |
| **C (`700 / K=4`)** | 1,059 | 0.910 | **1.000** | 0.9733 | 9.00% | `0.8499 ± 0.0052` | **1.000** | `0.9655` | **4.0%** | `75 / 0 / 1` |
| **D (`700 / K=6`, Winner)** | 1,059 | 0.872 | **1.000** | **0.9867** | 13.38% | `0.8532 ± 0.0031` | **1.000** | **`0.9770`** | **4.0%** | `75 / 1* / 3` |

*\*All `75/75` answerable LLM evaluations per config completed with `0` excluded API failures after one recovered Trial-1 `504` timeout. Adding `Top-K=6` increased off-document chunks (`6% -> 12.3%` and `9% -> 13.4%`), yet citation filtering kept `Extraneous Citation Rate` flat (`4%` on `700`) with `0.0%` hallucinations.*

3. **Post-Rebuild Evaluation & Quota Note**: After ChromaDB rebuild (`ingest.py --force`, `1,059` chunks verified `MISSING_META: 0`), live retrieval verification repeated cleanly (`Recall@6=1.000`, `MRR=1.000`, `Context Recall=0.9867`). An attempted post-rebuild `--with-llm` refresh hit the Gemini Free Tier daily **`500` requests/day quota ceiling** (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, `retryDelay: 68631s`) stacked after the `12`-trial sweep and was cancelled cleanly rather than overwriting the intact `completed` [evaluation_report.json](backend/app/evaluation/evaluation_report.json). An independent 30-question live audit earlier scored `29/30` clean passes (`0` unsupported numbers; `30/30` citation accuracy). See [docs/evaluation.md](docs/evaluation.md).

### Running Tests & Lint Checks

```bash
# Backend lint + full test suite (verified: Ruff clean, 39 passed)
ruff check backend tests --no-cache
backend/.venv/Scripts/python.exe -m pytest tests -q

# Frontend test suite, production build & runtime audit (verified: 6 passed, 0 prod vulns)
cd frontend && npm test -- --run && npm run build && npm audit --omit=dev
```

---

## 12. Deployment Guide (Render + Vercel)

### Live Production Endpoints
- **Vercel Frontend:** https://finbase-ai-support-sigma.vercel.app
- **Render Backend API:** https://finbase-rag-api.onrender.com
- **Render Health Endpoint:** https://finbase-rag-api.onrender.com/health (`6` PDFs, `1,059` indexed chunks)

### Backend on Render (`render.yaml`)
1. Connect your GitHub repository to Render as a **Blueprint** or **Web Service** with `Root Directory = backend` and `PYTHON_VERSION = 3.11.11`.
2. Render runs:
   - **Build Command**: `pip install --upgrade pip && pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt && python scripts/ingest.py`
   - **Start Command**: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path**: `/health`
3. Set secrets and origin configuration in the Render Dashboard (`TRUST_PROXY_HEADERS=true`, CPU thread/memory caps, and `ADMIN_INGEST_TOKEN` generation are pre-configured in `render.yaml`):
   - `GEMINI_API_KEY`: Your Gemini API key (`sync: false`, set manually)
   - `CORS_ORIGINS`: Exact Vercel frontend origin (`https://finbase-ai-support-sigma.vercel.app`, `sync: false`, set manually)
   - `ADMIN_INGEST_TOKEN`: Auto-generated via `generateValue: true` (or override manually to protect `POST /api/ingest` and `POST /api/evaluation/run`)
4. **Memory & Cold-Start Behavior on Free Tier (`512 MB` RAM)**: `render.yaml` installs CPU-only PyTorch to keep the build slim (`~753 MiB`), caches HuggingFace files under `./.hf_cache`, and `embeddings.py` loads `all-MiniLM-L6-v2` lazily on first query so Uvicorn binds `$PORT` immediately. The first cold query after inactivity takes ~`50–60s`; subsequent warm queries execute in `<1s–3.6s`. If an ephemeral container boots with an empty vector directory, `AUTO_INGEST_ON_STARTUP=true` re-ingests `backend/data/*.pdf` automatically.

### Frontend on Vercel (`frontend/vercel.json`)
1. Import or link the `frontend/` directory in Vercel (`finbase-ai-support`).
2. Framework preset: **Vite** (`npm run build`, output `dist`).
3. Add Production Environment Variable:
   - `VITE_API_BASE_URL` = `https://finbase-rag-api.onrender.com`
4. Deploy with `vercel deploy --prod` and ensure Render `CORS_ORIGINS` includes `https://finbase-ai-support-sigma.vercel.app` (without trailing slash).

---

## 13. Limitations & Future Improvements

- **Known Limitations**:
  - Gemini Free Tier imposes `15` RPM and `500` requests/day (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`). After completing the 12-trial A/B/C/D comparison (`~305` API calls) atop earlier verification runs, an attempted post-rebuild `--with-llm` refresh hit the `500`/day ceiling (`retryDelay: ~19h`) and returned `HTTP 429` safely in the UI; upgraded billing or quota reset restores live generation without code changes.
  - Compound multi-intent queries combining 3+ sub-questions into one prompt (`audit_phase2` case `B1`) can leave one sub-topic outside `Top-K=6` when no query decomposition or cross-encoder reranker is present; FinBase abstains honestly on the unretrieved sub-topic rather than hallucinating.
  - Conversation history uses bounded per-worker process memory (`deque(maxlen=6)`) rather than distributed Redis storage.
  - `npm audit --omit=dev` shows `0` runtime vulnerabilities; full `npm audit` reports `8` dev-only advisories inside transitive `vitest@2.x` / `jsdom@25.x` test packages whose fixes require semver-major upgrades (`vitest@5.x`, `jsdom@31.x`).
  - Two table cells in the original source PDFs (`sample_4.pdf` row `SAV-OPS-403`: `₹5,00,0` and `sample_5.pdf` Section 21: `₹1,00,0`) contain formatting typos in the source PDFs themselves; FinBase preserves exact source digits rather than guessing.
- **Future Improvements**:
  - Cross-encoder reranker (`BAAI/bge-reranker-base`) and multi-intent sub-query decomposition.
  - Redis-backed session memory for multi-worker horizontal scaling.
  - Token-by-token SSE streaming responses and Docker Compose container orchestration.

---

## 14. 5-Minute Presentation Script

See [docs/demo-script.md](docs/demo-script.md) for the complete timed presentation script, live demo questions, and interview Q&A guide.
