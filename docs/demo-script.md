# FinBase AI Customer Support Assistant — 5-Minute Video Presentation Script

**Target Duration:** 4:45 – 5:00 (Maximum 5:00)  
**Presenter:** Candidate — ARTH Python Full Stack Developer Assignment  

---

## 0:00 – 0:30 | Problem Statement & Why RAG Is Required

**On Screen:** Title slide / FinBase AI home interface showing the 6 Knowledge Base policy domains and `Live RAG Ready` indicator.

**Script:**
> "Hi, I'm presenting **FinBase AI**, a security-hardened FinTech Customer Support Assistant built using Retrieval-Augmented Generation.  
> In regulated banking and lending, a generic LLM chatbot is unacceptable because parametric weights hallucinate interest rates, miss GST clauses, or confuse calendar days with business days.  
> To guarantee financial accuracy, every customer answer in FinBase AI is grounded strictly in six supplied official policy PDFs — covering Fixed Deposits & Wealth, UPI & Payments, Credit Cards, Savings Accounts, Personal Loans, and KYC & Security — with deterministic backend citations, API protections, and safe abstention whenever evidence is missing."

---

## 0:30 – 1:15 | System Architecture & Hardened Ingestion

**On Screen:** `docs/architecture.mmd` / Mermaid diagram in `README.md`, then briefly show `backend/app/security.py`, `dependencies.py`, and `scripts/ingest.py`.

**Script:**
> "The system separates **offline ingestion** from **online customer querying** so embeddings are never recomputed during user requests.  
> During ingestion, `scripts/ingest.py` verifies SHA-256 hashes and our `index_schema_version` (`v2`) across all six PDFs — skipping unchanged documents in milliseconds and cleanly replacing chunks when chunk settings or files update.  
> On the API side, our FastAPI backend protects administrative routes (`/api/ingest` and `/api/evaluation/run`) via constant-time `X-Admin-Token` authentication, enforces proxy-safe sliding-window rate limiting on `/api/chat`, and handles Gemini `429` quota and `503` demand spikes using bounded exponential backoff with jitter."

---

## 1:15 – 2:00 | PDF Preprocessing, Financial Tables & Chunking

**On Screen:** Show `backend/app/services/document_loader.py`, `table_extractor.py`, and `chunking.py`.

**Script:**
> "Inspecting the six source PDFs uncovered two real data engineering pitfalls:  
> First, the PDF generator encoded the Indian Rupee symbol `₹` in `ZapfDingbats` spans that extract as `'I'` (`I1,000`). Our loader repairs currency directly at span level without touching English `'I'` tokens like `ISO 27001`.  
> Second, financial tables span page breaks and lose context when split. Our extractor runs PyMuPDF with `pdfplumber` fallback, propagates column headers across pages, converts rows into header-bound `Header: Value` records, and our chunker attaches each section's intro context (`Context: ...`) directly to table chunks while keeping FAQs atomic (`1,059` chunks at `700` chars / `100` overlap)."

---

## 2:00 – 2:40 | ChromaDB, Hybrid BM25 Retrieval & Grounded Prompting

**On Screen:** Show `backend/app/services/retriever.py` and `backend/app/services/rag_pipeline.py`.

**Script:**
> "For embeddings, I run local `all-MiniLM-L6-v2` with L2 normalization and persistent ChromaDB (`hnsw:space='cosine'`), eliminating paid embedding API costs.  
> Because repeated FAQ templates crowd out policy tables and Chroma's default HNSW `search_ef` can drop exact matches, `retriever.py` pairs HNSW candidates with an in-memory exact NumPy cosine sweep and corpus-wide **Okapi BM25** scoring (`0.72` cosine + `0.28` BM25 + corroboration boost), expands FinTech terms and customer synonyms like *'stolen card'* -> *'freeze/block emergency'*, deduplicates clones, and gates at `0.52` plus missing-product detection.  
> Gemini (`gemini-3.5-flash-lite`, `temperature=0.1`) receives XML-isolated context and never generates citations — `citation_service.py` maps PDF filename, page, section, and policy code deterministically from Chroma metadata."

---

## 2:40 – 3:20 | Controlled Comparison & Measured Evaluation Results

**On Screen:** Show `backend/app/evaluation/evaluation_report.json` or `docs/evaluation.md` (A/B/C/D comparison table).

**Script:**
> "We ran a fair, repeatable controlled comparison across `chunk_size=500` and `700` with `Top-K=4` and `6` — executing 3 independent live Gemini trials per configuration (`12` full benchmark runs) while separating retrieval-only metrics from API telemetry (`429`/`503`/timeout counts) and measuring whether extra slots 5–6 add irrelevant context.  
> Although `500 / K=4` topped single-metric `Precision@4` (`0.94`), it scored worst end-to-end (`0.8187` Answer Correctness, `0.9425` Citation Accuracy). Selecting **`chunk=700, overlap=100, top_k=6` (Config D)** delivered the strongest balance: **100% Recall@6**, **1.000 MRR**, **0.9867 Context Recall**, **0.9770 mean Citation & Abstention Accuracy** (`1.000` in our saved `evaluation_report.json` alongside `0.8705` Answer Correctness), **0.0% Hallucination Rate**, half the extraneous citations of `500`-char configs (`4%` vs `8%`), and **`29/30`** passes (`0` unsupported numbers) on a 30-question adversarial audit."

---

## 3:20 – 4:30 | Live Application Demonstration

**On Screen:** Live browser view of the FinBase AI React UI (`http://127.0.0.1:5173`) connected to FastAPI (`http://127.0.0.1:8000`).

**Exact Demonstration Queries to Run Live:**
1. **Customer Synonym / Emergency Query:** Type *"My card is stolen. How can I stop it?"*  
   - **Point out:** Hybrid BM25 + synonym expansion retrieves `sample_6.pdf` Section 6 (`Toggle 'Freeze All Cards'`, `1800-FIN-BASE`), rendered with clean bolding and expandable verified policy citations.
2. **Product Cashback & Exclusions Query:** Click or ask *"What cashback does the FinBase Neo credit card offer?"*  
   - **Point out:** Flat `1.0%` unlimited cashback plus all exclusions (`fuel`, `wallet reloads`, `cash withdrawals`, `government utilities`) backed by `sample_3.pdf` Page 1.
3. **Multi-Turn Follow-up Conversation:**  
   - Turn 1: *"What is the FD interest rate for one year?"* -> Shows `7.50% p.a.` regular (`sample_1.pdf`).  
   - Turn 2: *"What about senior citizens?"* -> Query rewriter binds FD tenure, retrieving `8.00% p.a.` (`+0.50% p.a.`).
4. **Out-of-Scope Hallucination Prevention:**  
   - Ask: *"Does FinBase offer a 30-year home loan?"*  
   - **Point out:** Amber **"Information Not Found in Knowledge Base"** badge, clean refusal in `<40 ms`, zero invented loan rates, and zero misleading citations.
5. **Responsive Mobile UI & KB Inspector:** Resize to mobile (`390px`) or click **KB & Eval** to inspect all `6 / 6 PDFs` (`1,059` chunks) and live evaluation metrics.

---

## 4:30 – 5:00 | Trade-offs, Challenges & Future Improvements

**On Screen:** Summary slide or `README.md` Limitations & Future Improvements section.

**Script:**
> "Key trade-offs include using local `all-MiniLM-L6-v2` + Okapi BM25 rather than a heavier neural cross-encoder (`bge-reranker-base`) to stay fast and lightweight on free-tier hosting, and keeping bounded session history in worker memory.  
> Even with `29/30` clean passes, our audit surfaced an honest limitation when three distinct questions are packed into one prompt (`B1`): `top_k=6` couldn't cover the third sub-question, and FinBase responsibly abstained on that missing slab rather than guessing.  
> Next steps would add sub-query decomposition, an optional cross-encoder reranker, Redis session persistence, SSE streaming, and Dockerization. Thank you!"

---

## Possible Follow-Up Interview Questions & Talking Points

1. **Why did you choose `Config D (chunk_size=700, top_k=6)` over `Config A (chunk_size=500, top_k=4)` despite `Config A` having higher `Precision@4` (`0.94` vs `0.872`)?**
   - Our 3-trial live-LLM experiment proved single-metric `Precision@K` is misleading: `500`-char splits with `K=4` fragmented tables and achieved the lowest `Answer Correctness` (`0.8187`) and `Citation Accuracy` (`0.9425`). Although `Top-K=6` increased off-doc context (`9% -> 13.4%`), backend citation cutoffs kept `Extraneous Citation Rate` at `4%` (vs `8%` for `chunk=500`) with `0.0%` hallucinations, giving **Config D** the best balance: `1.000` Recall@6, `0.9867` Context Recall, `0.9770` mean Citation Accuracy, `0.8532` mean Answer Correctness (`0.8705` in saved `evaluation_report.json`), and `~76 ms` retrieval latency.
2. **How does your Okapi BM25 + synonym expansion avoid diluting scores on unmatched synonyms?**
   - `retriever.py` separates original query tokens from disjunctive synonym expansion tokens (`frozen`/`block`/`emergency`/`protection`). Matched synonyms contribute positive BM25 signal with modest weight (`0.70`), while un-matched synonym variants never inflate `max_possible` in the denominator.
3. **How do you protect administrative routes and chat endpoints from abuse?**
   - Both `/api/ingest` and `/api/evaluation/run` enforce constant-time `X-Admin-Token` checks (`401` on invalid, `403` when unset). `/api/chat` enforces a sliding-window IP rate limiter (`429` + `Retry-After`) backed by `resolve_client_ip()` that ignores spoofed `X-Forwarded-For` headers unless both `TRUST_PROXY_HEADERS=true` and the peer IP falls within `TRUSTED_PROXY_CIDRS`.
4. **How do you prevent the LLM from hallucinating numbers, citations, or overriding instructions?**
   - Gate 1 (`0.52` threshold + `_find_missing_product_phrase`) blocks out-of-scope domains before LLM calls; Gate 2 wraps chunks and queries in XML tags under strict non-invention rules (`temperature=0.1`) with `429`/`503` backoff retry; Gate 3 (`_is_full_llm_abstention`) suppresses citations on true refusals while `citation_service.py` derives `sources` solely from Chroma metadata.
5. **How did you fix false-positive errors in `metrics.py` (`numeric_groundedness`) without weakening hallucination detection?**
   - Instead of ignoring all user-question numbers globally (which could allow false agreement), `numeric_groundedness()` exempts prompt-echoed numbers *only* inside negation sentences (e.g., `"No, you cannot immediately send ₹50,000..."`) and expands Indian `L`/`Lakh`/`Cr` shorthand before set comparison.
