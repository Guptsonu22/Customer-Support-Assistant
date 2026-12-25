# FinBase AI Customer Support Assistant — System Architecture

## 1. Architectural Overview

FinBase AI is a security-hardened Retrieval-Augmented Generation (RAG) application engineered for high-precision financial customer support across six official FinBase product manuals (`sample_1.pdf` through `sample_6.pdf`, 152 pages total, `1,059` indexed chunks under schema `v2`). Rather than relying on an LLM's parametric memory, every answer is grounded exclusively in retrieved, cited policy passages, with strict abstention gates when information is missing or out of scope.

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

## 2. Offline Ingestion & Preprocessing Pipeline

1. **Verification & Change Detection (`scripts/ingest.py`, `app/services/vector_store.py`)**:
   - Verifies all six required PDFs (`sample_1.pdf`–`sample_6.pdf`) exist without fabrication.
   - Computes SHA-256 file hashes and checks `index_version: "2"` (`INDEX_SCHEMA_VERSION = "2"`), `chunk_size` (`700`), and `chunk_overlap` (`100`) in `ingestion_manifest.json` so unchanged PDFs skip re-indexing cleanly while configuration or schema upgrades trigger clean atomic re-indexing without mixing old and new chunks.
2. **Font-Aware Extraction & Currency Repair (`app/services/document_loader.py`, `app/services/preprocessing.py`)**:
   - Inspects PDF font span metadata (`"Zapf" in span["font"]`) directly so `ZapfDingbats`-encoded `₹` glyphs never collapse into `'I'` (`I1,000`), while regex fallback preserves English `'I'` tokens (`ISO 27001`).
   - Strips Table-of-Contents anchor clutter (`#section-N`) while preserving all Document Codes, Effective Dates (`October 1, 2026`), percentages, GST clauses, and `business days` vs `calendar days` qualifiers.
3. **Cross-Page Financial Table Extraction (`app/services/table_extractor.py`)**:
   - Uses PyMuPDF `find_tables()` as primary extractor with `pdfplumber` fallback when needed.
   - Propagates active column headers across page splits (`PAY-ERR-504` on `sample_2.pdf` page 3; `Account Closure Fee` on `sample_4.pdf` page 9) and serializes rows as header-bound key-value records (`Tenure Bucket: ... | Regular Customer Rate (p.a.): 7.50% p.a.`).
4. **Section-Aware & Contextualized Table Chunking (`app/services/chunking.py`)**:
   - Attaches preceding parent section introduction prose (`Context: ...`) alongside product category banners (`[Structured Table | <category> | <section> | Page N]`) to every structured table chunk so table rows retain narrative intent across splits.
   - Keeps FAQ Q&A pairs (`Q001:`–`Q100:`) atomic, splits long narrative prose via `RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)`, and records SHA-1 `canonical_signature` hashes (`1,059` chunks total).

---

## 3. Embeddings, ChromaDB, and Hybrid BM25 Retrieval

- **Local Embeddings (`app/services/embeddings.py`)**: Loads `sentence-transformers/all-MiniLM-L6-v2` once under a thread-safe singleton lock to produce L2-normalized 384-dimensional vectors with zero embedding API fees.
- **Persistent Vector Store (`app/services/vector_store.py`)**: Persists embeddings, documents, and metadata in ChromaDB (`PersistentClient`, `hnsw:space="cosine"`) alongside `ingestion_manifest.json` (`index_version: "2"`).
- **Hybrid Exact Cosine + Okapi BM25 Retriever (`app/services/retriever.py`)**:
  - Expands banking abbreviations and customer synonyms (`FD`, `OVD`, `MAD`, `TAT`, `lakh`/`1,00,000`, `stolen`/`lost`/`misplaced`/`stop card -> freeze block emergency protection`, `break FD -> premature liquidation`) while weighting matched synonyms disjunctively so un-matched synonym variants never dilute BM25 normalization.
  - Fetches top candidates from Chroma HNSW plus exact in-memory NumPy dot-product search (`emb_matrix @ q_vec`, preventing HNSW `search_ef` candidate misses) and corpus-wide Okapi BM25 IDF search (`k1=1.4`, `b=0.75`).
  - Combines normalized semantic score (`0.72`) and Okapi BM25 (`0.28`) plus a `+0.05` corroboration boost when both signals confirm relevance, deduplicates repeated FAQ clones by `canonical_signature` (prioritizing `structured_table > policy_section > faq`), slices `TOP_K=6`, and enforces both `MIN_RELEVANCE_SCORE=0.52` and `_find_missing_product_phrase()`.

---

## 4. Security, Resilience, Grounded Generation & Citations

- **Administrative Authorization (`app/security.py`, `routes/documents.py`, `routes/evaluation.py`)**: Both `POST /api/ingest` and `POST /api/evaluation/run` require constant-time (`hmac.compare_digest`) validation of `X-Admin-Token` (`401` on invalid/missing token, `403` if unset server-side).
- **Proxy-Safe Chat Rate Limiting (`app/security.py`, `routes/chat.py`)**: Thread-safe `SlidingWindowRateLimiter` protects `POST /api/chat` (`20 requests / 60s` default) returning `HTTP 429` + `Retry-After`. `resolve_client_ip()` ignores arbitrary `X-Forwarded-For` / `X-Real-IP` spoofing unless `TRUST_PROXY_HEADERS=true` and the socket peer belongs to `TRUSTED_PROXY_CIDRS`.
- **Resilient LLM Service (`app/services/llm_service.py`)**: Implements `BaseLLMProvider` via the official `google-genai` SDK (`gemini-3.5-flash-lite`, `temperature=0.1`, `timeout=30.0s`) with bounded exponential backoff + randomized jitter and `Retry-After` respect across both `429 RESOURCE_EXHAUSTED` (raising `LLMRateLimitError` -> `HTTP 429`) and transient `502`/`503 UNAVAILABLE` spikes without exposing credentials or stack traces.
- **Grounded Prompting & Backend Citations (`app/services/rag_pipeline.py`, `citation_service.py`)**: XML delimiter isolation (`<CONVERSATION_HISTORY>`, `<RETRIEVED_CONTEXT>`, `<CUSTOMER_QUESTION>`) + 13-rule `SYSTEM_PROMPT`. Citations (`document`, `document_category`, `document_code`, `effective_date`, `section`, `page`, `policy_reference`, `excerpt`, `relevance_score`) come strictly from ChromaDB metadata, and `_is_full_llm_abstention()` suppresses citations on true refusals while preserving valid citations on partial caveats.
