# Implementation Plan — FinBase AI Customer Support Assistant

**Document Version:** 1.0  
**Status:** All 8 Phases Implemented & Verified Locally  

---

## Phase 1: Workspace Inspection, Dataset Validation & Environment Setup
- **Steps**:
  1. Locate and verify all six official FinBase PDFs (`sample_1.pdf`–`sample_6.pdf`) and assignment specifications (`AIML_Engineering_Assignment.docx`) without modifying originals.
  2. Inspect raw PDF text streams and rendered page images to identify font-encoding anomalies (`ZapfDingbats` currency symbol `I` -> `₹`) and cross-page table splits.
  3. Configure Python virtual environment (`backend/.venv`) with pinned core dependencies and initialize project folder structure (`backend/`, `frontend/`, `tests/`, `docs/`).
- **Deliverables**: `backend/data/sample_1..6.pdf`, `backend/app/config.py`, `backend/.env.example`, `backend/requirements.txt`, `.gitignore`.

## Phase 2: Document Ingestion, Preprocessing & Section-Aware Chunking
- **Steps**:
  1. Implement `preprocessing.py` (`normalize_financial_symbols`, TOC anchor removal, page-1 metadata extraction, policy reference extraction, canonical signature hashing).
  2. Implement `table_extractor.py` (PyMuPDF `find_tables()` primary + lazy `pdfplumber` fallback + active header propagation across page boundaries + key-value row serialization).
  3. Implement `document_loader.py` (bounding-box table deduplication, vertical reading-order reconstruction, SHA-256 verification).
  4. Implement `chunking.py` (section-aware, FAQ-atomic, table-preserving splitter using `RecursiveCharacterTextSplitter`).
  5. Build `scripts/inspect_documents.py` to validate extracted `₹` counts (`686` total) and chunk metadata.
- **Deliverables**: `document_loader.py`, `preprocessing.py`, `table_extractor.py`, `chunking.py`, `inspect_documents.py`.

## Phase 3: Embeddings, Persistent ChromaDB & Hybrid Retrieval
- **Steps**:
  1. Implement singleton `EmbeddingService` (`all-MiniLM-L6-v2`, L2-normalized) in `embeddings.py`.
  2. Implement `ChromaVectorStore` in `vector_store.py` (cosine HNSW collection, `ingestion_manifest.json` hash verification, atomic per-document replacement).
  3. Build `scripts/ingest.py` with pre-parse SHA-256 skip check (`0.25 s` on unchanged runs) and run initial ingestion (`970` chunks).
  4. Implement `KnowledgeRetriever` in `retriever.py` (hybrid dense + pre-tokenized lexical scoring, canonical signature deduplication, calibrated `MIN_RELEVANCE_SCORE=0.52`, and product-specifier verification).
- **Deliverables**: `embeddings.py`, `vector_store.py`, `retriever.py`, `scripts/ingest.py`, persisted `backend/vector_store/`.

## Phase 4: Grounded LLM, Citations, Memory & FastAPI Backend
- **Steps**:
  1. Implement `BaseLLMProvider` and `GeminiLLMProvider` (`google-genai` SDK, timeout & credential guards) in `llm_service.py`.
  2. Implement `citation_service.py` (metadata-only citation mapping + weak-tail filtering) and `conversation_service.py` (bounded history + follow-up query rewriting).
  3. Implement `rag_pipeline.py` (3-gate grounded workflow with 13-rule `SYSTEM_PROMPT` and XML prompt-injection delimiters).
  4. Wire FastAPI routes (`health.py`, `chat.py`, `documents.py`, `evaluation.py`), CORS, lifespan auto-ingestion guard, and sanitized error handlers in `main.py`.
- **Deliverables**: `llm_service.py`, `citation_service.py`, `conversation_service.py`, `rag_pipeline.py`, `dependencies.py`, `schemas/*`, `routes/*`, `main.py`.

## Phase 5: FinTech React + Tailwind Frontend
- **Steps**:
  1. Scaffold Vite + React + Tailwind CSS v4 app (`package.json`, `vite.config.js`, `index.css`, `index.html`).
  2. Implement Axios API layer (`services/api.js`) and `localStorage`-backed session hook (`hooks/useChat.js`).
  3. Build UI components (`Header.jsx`, `Sidebar.jsx`, `ChatWindow.jsx`, `ChatMessage.jsx`, `ChatInput.jsx`, `SourceReferences.jsx`, `SuggestedQuestions.jsx`, `LoadingIndicator.jsx`, `ErrorMessage.jsx`) and `Home.jsx` including the **KB & Eval** modal.
- **Deliverables**: Complete `frontend/` application passing `vite build`.

## Phase 6: Evaluation Benchmark & Automated Test Suites
- **Steps**:
  1. Author 29 verified benchmark questions across all 6 PDFs and 8 query categories (`test_questions.json`).
  2. Implement `metrics.py` and `evaluate.py` with multi-configuration comparison and honest LLM-skip handling when `GEMINI_API_KEY` is absent.
  3. Author 7 backend test modules in `tests/` (`20` tests) and frontend test suite in `frontend/src/__tests__/App.test.jsx` (`4` tests).
- **Deliverables**: `backend/app/evaluation/*`, `tests/*.py`, `App.test.jsx`.

## Phase 7: Execution, Tuning, Debugging & Live Verification
- **Steps**:
  1. Calibrate `MIN_RELEVANCE_SCORE` (`0.35` -> `0.52`), pre-tokenize lexical cache (`101 ms` -> `~48 ms`), and optimize `ingest.py` pre-hash check (`57 s` -> `0.25 s`).
  2. Execute `ruff check --select F`, full 20-test Pytest suite, 4-test Vitest suite, and Vite production build.
  3. Start live FastAPI (`127.0.0.1:8000`) and Vite (`127.0.0.1:5173`) servers and verify desktop + mobile UI, **KB & Eval** modal, out-of-scope abstention, and unconfigured-key error handling in a real browser.
- **Deliverables**: Verified `evaluation_report.json` (`Recall@4 = 1.000`, `MRR = 1.000`, `Section Hit Rate = 1.000`, `Abstention Gate = 1.000`), `20/20` backend tests, `4/4` frontend tests.

## Phase 8: Deployment Prep, Documentation & GitHub Readiness
- **Steps**:
  1. Create `render.yaml`, `frontend/vercel.json`, `README.md`, `docs/architecture.md`, `docs/architecture.mmd`, `docs/evaluation.md`, `docs/demo-script.md`, and the 6 pre-build engineering documents in `docs/`.
  2. Configure `.gitignore` and `.gitattributes` (`*.pdf binary`), verify zero secrets tracked, and commit cleanly to local `main` branch.
- **Deliverables**: Git-ready repository ready for push, Render/Vercel deployment, `GEMINI_API_KEY` evaluation (`--with-llm`), and 5-minute video recording.
