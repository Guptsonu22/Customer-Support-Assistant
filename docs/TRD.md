# Technical Requirements Document (TRD) — FinBase AI Customer Support Assistant

**Document Version:** 1.0  
**Related Documents:** [PRD.md](PRD.md), [architecture.md](architecture.md), [BACKEND_SCHEMA.md](BACKEND_SCHEMA.md)  

---

## 1. Frontend Stack

| Technology | Version / Spec | Purpose & Rationale |
|---|---|---|
| **React** | `^18.3.1` | Component-driven UI for chat state, session management, expandable citations, and diagnostics modal. |
| **Vite** | `^6.0.5` | Fast HMR development server and lightweight production bundling (`dist/`). |
| **JavaScript (ES Modules)** | ES2022+ | Clean, interview-readable React hooks and functional components without build overhead. |
| **Tailwind CSS** | `^4.0.0` (`@tailwindcss/vite`) | Utility-first responsive FinTech SaaS styling with CSS custom variables in `src/index.css`. |
| **Lucide React** | `^0.468.0` | Crisp, consistent banking and status iconography. |
| **Axios** | `^1.7.9` | Typed request timeouts (`45s`), base URL configuration via `VITE_API_BASE_URL`, and structured error extraction. |
| **Vitest + Testing Library** | `^2.1.8` / `^16.1.0` | Automated component and API-mocked UI verification (`jsdom`). |

---

## 2. Backend Stack

| Technology | Version / Spec | Purpose & Rationale |
|---|---|---|
| **Python** | `3.11+` (verified locally on `3.14.2`; pinned `3.11.11` in `render.yaml`) | Modern typing, async ASGI ecosystem, and broad ML/PDF wheel support on Linux hosts. |
| **FastAPI** | `>=0.115.0,<1.0.0` (verified `0.134.0`) | High-performance REST endpoints, automatic OpenAPI `/docs`, dependency/container management, and global exception handlers. |
| **Pydantic & pydantic-settings** | `>=2.10.0` / `>=2.6.0` | Strict request validation, typed `.env` configuration loading, and structured JSON response contracts. |
| **Uvicorn** | `>=0.32.0,<1.0.0` (`0.41.0`) | Production ASGI server supporting Render `$PORT` binding. |

---

## 3. Document Processing, AI Models & Vector Database

| Component | Implementation | Technical Rationale |
|---|---|---|
| **Primary PDF Extractor** | `pymupdf` (`1.28.2`) | Fast page-level text, bounding-box filtering, span font inspection (`ZapfDingbats` `₹` repair), and built-in `find_tables()`. |
| **Table Fallback Extractor** | `pdfplumber` (`0.11.11`) | Lazy-loaded fallback triggered only when PyMuPDF fails, collapses columns, or misses drawn grid tables. |
| **Section-Aware Chunker** | `langchain-text-splitters` (`1.2.0`) + custom AST/state parser (`chunking.py`) | Preserves structured tables row-by-row and FAQ Q&A pairs atomically while splitting long clauses (`chunk_size=700`, `chunk_overlap=100`). |
| **Embedding Model** | `sentence-transformers` (`6.3.0`, `all-MiniLM-L6-v2`) | Local 384-dim L2-normalized embeddings; eliminates paid embedding API cost and runs inference in ~25–50 ms on CPU. |
| **Vector Database** | `chromadb` (`1.5.9`, `PersistentClient`) | Zero-infrastructure persistent local SQLite + HNSW vector index configured with `hnsw:space="cosine"`. |
| **LLM Provider** | Official `google-genai` SDK (`3.12.0`, `gemini-3.5-flash-lite`) | Encapsulated behind `BaseLLMProvider` in `llm_service.py` so additional providers can be added without modifying RAG orchestration. |

---

## 4. Authentication & Access Control Method

- **Customer Endpoints (`/health`, `/api/chat`, `/api/chat/reset`, `/api/documents`, `/api/evaluation`)**: Openly accessible to the frontend customer support interface; no customer PII or account credentials are collected or persisted.
- **Administrative Ingestion (`POST /api/ingest`)**: Protected by `X-Admin-Token` compared in constant time via `hmac.compare_digest` against `ADMIN_INGEST_TOKEN`. In non-development environments (`ENVIRONMENT != "development"`), missing `ADMIN_INGEST_TOKEN` returns HTTP `403 Forbidden`.
- **LLM Credentials**: `GEMINI_API_KEY` is read strictly on the backend from environment variables / `backend/.env` and never transmitted to the frontend or exposed in error messages.

---

## 5. API Contract Summary

| Method | Path | Request / Parameters | Success Status | Error Codes |
|---|---|---|---|---|
| `GET` | `/health` | None | `200 OK` (`HealthResponse`) | `503` (DB error) |
| `POST` | `/api/chat` | `ChatRequest` (`question`, optional `conversation_id`, `category_filter`, `top_k`) | `200 OK` (`ChatResponse`) | `422` validation, `502` LLM provider, `503` missing key/DB, `504` timeout |
| `POST` | `/api/chat/reset` | `ConversationResetRequest` (`conversation_id`) | `200 OK` (`ConversationResetResponse`) | `422` validation |
| `GET` | `/api/documents` | None | `200 OK` (`DocumentsResponse`) | `503` DB error |
| `GET` | `/api/evaluation` | None | `200 OK` (saved report JSON) | `404` report missing |
| `POST` | `/api/evaluation/run` | Optional `EvaluationRunRequest` (`run_llm_eval`, `top_k`) | `200 OK` (live benchmark JSON) | `503` DB error |
| `POST` | `/api/ingest` | Header `X-Admin-Token`, optional `IngestRequest` (`force_reindex`) | `200 OK` (`IngestResponse`) | `401` invalid token, `403` disabled in prod |

---

## 6. Cloud / Deployment Setup

- **Backend (Render via `render.yaml`)**:
  - `rootDir: backend`, `PYTHON_VERSION: "3.11.11"`
  - `buildCommand: pip install -r requirements.txt && python scripts/ingest.py`
  - `startCommand: uvicorn app.main:app --host 0.0.0.0 --port $PORT`
  - `healthCheckPath: /health`
  - **Persistence Strategy**: `AUTO_INGEST_ON_STARTUP=true` automatically re-indexes `backend/data/sample_*.pdf` at startup if an ephemeral Render Free container restarts with an empty vector store; on paid tiers, a Render Persistent Disk can be mounted to `VECTOR_STORE_DIR`.
- **Frontend (Vercel via `frontend/vercel.json`)**:
  - `rootDirectory: frontend`, Vite build (`npm run build` -> `dist`), SPA rewrite to `/index.html`, `VITE_API_BASE_URL` pointing to the Render service URL.

---

## 7. Security Requirements

1. **Prompt Injection Isolation**: Customer messages, conversation history, and retrieved PDF text are wrapped in explicit XML delimiters (`<RETRIEVED_CONTEXT>`, `<CONVERSATION_HISTORY>`, `<CUSTOMER_QUESTION>`) and treated as untrusted data under strict system instructions.
2. **Error Sanitization**: Global FastAPI exception handlers catch `LLMConfigurationError`, `LLMTimeoutError`, `LLMProviderError`, `VectorStoreError`, and unexpected exceptions without exposing stack traces or secret keys.
3. **CORS Restriction**: Allowed origins parsed from `CORS_ORIGINS` (defaulting to local Vite origins, configurable for Vercel domain).
4. **Repository Hygiene**: `.gitignore` ignores `.env` files, virtualenvs, and runtime vector DB binaries; `.gitattributes` protects `*.pdf` files from CRLF line-ending corruption.

---

## 8. Performance Requirements & Engineering Decisions

- **Single-Load Model Singleton**: `get_embedding_service()` caches the `SentenceTransformer` instance once per process under a thread lock.
- **Pre-Hash Incremental Skip**: `scripts/ingest.py` computes SHA-256 digests before opening PDFs with PyMuPDF, reducing unchanged re-ingestion checks from ~57 s to `0.25 s`.
- **Pre-Tokenized Hybrid Cache**: `KnowledgeRetriever._get_indexed_corpus()` tokenizes all 970 chunks once into memory, reducing warm hybrid retrieval latency from ~101 ms to ~31–48 ms (`51.28 ms` mean including cold cache build).
- **Decoupled LLM Provider**: Keeping Gemini behind `BaseLLMProvider` allows swapping to OpenAI, Anthropic, Groq, or local Ollama by adding one provider class without changing routes, retrieval, or citations.
