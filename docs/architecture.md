# FinBase AI Customer Support Assistant — System Architecture

## 1. Architectural Overview

FinBase AI is a modular Retrieval-Augmented Generation (RAG) application engineered specifically for high-precision financial customer support across six official FinBase product manuals (`sample_1.pdf` through `sample_6.pdf`, 151 pages total). Rather than relying on an LLM's parametric memory, every answer is grounded exclusively in retrieved, cited policy passages, with strict abstention gates when information is missing or out of scope.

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

## 2. Offline Ingestion & Preprocessing Pipeline

1. **Verification & Change Detection (`scripts/ingest.py`)**:
   - Verifies all six required PDFs (`sample_1.pdf`–`sample_6.pdf`) exist without fabrication.
   - Computes SHA-256 file hashes before parsing PDFs so unchanged files skip re-indexing in milliseconds.
   - When a file hash or chunking configuration changes, existing chunks for that filename are atomically deleted before upserting updated chunks.
2. **Font-Aware Extraction & Currency Repair (`app/services/document_loader.py`, `app/services/preprocessing.py`)**:
   - Inspection of the source PDFs revealed that `₹` currency symbols were encoded using `ZapfDingbats` spans (`n` / `I`), causing standard extractors to output `I1,000` instead of `₹1,000`.
   - The loader inspects span font metadata directly (`"Zapf" in span["font"]`) and normalizes corrupted currency markers without ever altering normal English `I` characters (`ISO 27001`, `Tier I`).
   - Table-of-Contents anchor boilerplate (`#section-N`) is stripped while preserving all Document Codes, Effective Dates (`October 1, 2026`), percentages, GST clauses, and day-type qualifiers (`business days` vs `calendar days`).
3. **Cross-Page Financial Table Extraction (`app/services/table_extractor.py`)**:
   - Uses PyMuPDF `find_tables()` as primary extractor with `pdfplumber` fallback when needed.
   - Tracks active column headers across page boundaries so split rows on subsequent pages (e.g., `PAY-ERR-504` on `sample_2.pdf` page 3, `Account Closure Fee` on `sample_4.pdf` page 9) retain their exact column headers.
   - Serializes rows as header-bound key-value records (`Tenure Bucket: 1 year to less than 2 years | Regular Customer Rate (p.a.): 7.50% p.a. | ...`) and suppresses raw disconnected cell text inside table bounding boxes.
4. **Section-Aware & FAQ-Atomic Chunking (`app/services/chunking.py`)**:
   - Keeps structured tables row-grouped with their table header banner attached to every split piece.
   - Keeps each FAQ Q&A unit (`Q001:`–`Q100:`) intact with its answer and policy clause code.
   - Uses `RecursiveCharacterTextSplitter` (default `chunk_size=700`, `chunk_overlap=100`) for long narrative sections and attaches a `canonical_signature` hash to every chunk to detect repeated template clauses during retrieval.

---

## 3. Embeddings, ChromaDB, and Hybrid Retrieval

- **Local Embeddings (`app/services/embeddings.py`)**: Uses `sentence-transformers/all-MiniLM-L6-v2` loaded once as a thread-safe singleton, producing L2-normalized 384-dimensional vectors with zero paid embedding API dependency.
- **Persistent Vector Store (`app/services/vector_store.py`)**: Uses ChromaDB `PersistentClient` configured with `hnsw:space="cosine"` and `ingestion_manifest.json` for deterministic document tracking.
- **Hybrid Retriever with Canonical Deduplication (`app/services/retriever.py`)**:
  - Combines dense cosine similarity (`0.78` weight) with a pre-tokenized lexical overlap score (`0.22` weight) emphasizing exact banking codes (`U69`, `15G`, `15H`, `2FA`, `Neo`, `Luxe`, `Metal`) and numeric amounts.
  - Fetches `fetch_k=24` candidates and applies **canonical signature deduplication** with tie-break preference for authoritative `structured_table` and `policy_section` chunks over cloned FAQ items (`Q001`–`Q100` repeat cyclically across pages 9–25 of the source PDFs).
  - Applies a calibrated relevance threshold (`MIN_RELEVANCE_SCORE=0.52`) plus product-specifier verification so out-of-scope product requests (e.g., 30-year home loan, car loan, health insurance) are safely rejected before generation.

---

## 4. Grounded Generation, Citations, and Memory

- **Conversation Memory (`app/services/conversation_service.py`)**: Bounded `deque(maxlen=6)` session store with context-aware follow-up query rewriting (expanding short referential follow-ups such as *"What about senior citizens?"* with prior session anchor context).
- **Configurable LLM Service (`app/services/llm_service.py`)**: Clean `BaseLLMProvider` abstraction implemented with the official `google-genai` SDK (`GeminiLLMProvider`), low temperature (`0.1`), HTTP request timeout handling, and strict non-exposure of credentials.
- **Backend-Controlled Citations (`app/services/citation_service.py`)**: Citations (`document`, `document_category`, `document_code`, `effective_date`, `section`, `page`, `policy_reference`, `excerpt`, `relevance_score`) are constructed exclusively from verified ChromaDB metadata — never generated by the LLM. If either the retrieval gate or LLM abstains, citations are suppressed (`sources: []`, `grounded: false`).
