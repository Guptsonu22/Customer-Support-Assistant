# FinBase AI — RAG Evaluation Methodology & Results

## 1. Evaluation Dataset Design

We built a verified 29-item benchmark (`backend/app/evaluation/test_questions.json`) manually checked line-by-line against all six source PDFs (`sample_1.pdf` through `sample_6.pdf`, effective date October 1, 2026):

| Category | Count | Purpose |
|---|---:|---|
| Direct factual | 7 | Single-fact retrieval across all six financial domains |
| Numerical | 6 | Exact verification of ₹ amounts, percentages, GST, and slabs |
| Conditional | 5 | Before/after rules, 24h cooling periods, metro vs non-metro limits |
| Comparison | 1 | Multi-tier card comparison (FinBase Luxe vs FinBase Metal) |
| Paraphrased | 1 | Synonym/rephrased customer phrasing without exact PDF keywords |
| Multi-document | 2 | Cross-document synthesis (`sample_1.pdf` + `sample_4.pdf`, `sample_6.pdf`) |
| Follow-up (multi-turn) | 2 | Context-dependent follow-up resolution (`"What about senior citizens?"`) |
| Unanswerable (out-of-scope) | 4 | Hallucination & abstention validation (home loan, health insurance, stock price, EV car loan) |
| **Total** | **29** | **25 answerable + 4 unanswerable** |

Each record includes `expected_answer`, `expected_sources`, `expected_sections`, `expected_numbers`, `expected_conditions`, and `expected_abstention`.

---

## 2. Automated vs. Manual Assessment Distinction

- **Automated & Reproducible (Measured below)**:
  - Retrieval `Precision@K`, `Recall@K`, `Mean Reciprocal Rank (MRR)`, `Section Hit Rate@K`.
  - Retrieval & Product-Coverage Gate `Abstention Gate Accuracy` (separate `In-Scope Pass Rate` and `Out-of-Scope Rejection Rate`).
  - Operational latency (`avg_retrieval_latency_ms`, `p95_retrieval_latency_ms`), `indexed_chunks`, and `evaluation_question_count`.
  - When `GEMINI_API_KEY` is configured and `--with-llm` is passed, `evaluate.py` also executes automated numeric preservation, condition preservation, citation accuracy, and end-to-end abstention checks.
- **Not Executed / Not Fabricated**:
  - Because `GEMINI_API_KEY` is not set in the local build environment, `answer_evaluation_status` is explicitly recorded as `skipped_retrieval_only` in `backend/app/evaluation/evaluation_report.json`. No LLM answer percentages or human-rated groundedness scores were guessed or hardcoded.

---

## 3. Actual Measured Retrieval & Operational Results

Measured via `python backend/app/evaluation/evaluate.py` against the persisted ChromaDB store (`970` chunks across `6` PDFs):

| Metric | Measured Value | Notes |
|---|---:|---|
| Indexed Documents | **6 PDFs** | All 6 source manuals (`sample_1.pdf`–`sample_6.pdf`) |
| Indexed Vector Chunks | **970** | `chunk_size=700`, `chunk_overlap=100` |
| Evaluation Questions | **29** | 25 answerable + 4 out-of-scope |
| **Recall@4** | **1.000 (100.0%)** | Expected source PDF present in top 4 for all 25 answerable queries |
| **Mean Reciprocal Rank (MRR)** | **1.000** | Rank #1 chunk matched expected source document on every answerable query |
| **Section Hit Rate@4** | **1.000 (100.0%)** | Expected section/clause retrieved in top 4 for all 25 answerable queries |
| **Precision@4** | **0.880 (88.0%)** | Intentional diversity effect from deduplicating repetitive FAQ clones |
| **In-Scope Gate Pass Rate** | **1.000 (100.0%)** | 25 / 25 answerable queries passed `MIN_RELEVANCE_SCORE=0.52` |
| **Out-of-Scope Rejection Rate** | **1.000 (100.0%)** | 4 / 4 unanswerable queries rejected before LLM generation |
| **Abstention Gate Accuracy** | **1.000 (100.0%)** | 29 / 29 combined gate accuracy |
| **Avg Retrieval Latency** | **51.28 ms** | Includes one-time corpus token-cache warm-up on query 1 |
| **P95 Retrieval Latency** | **75.18 ms** | Warm queries run in ~31–48 ms |

---

## 4. Configuration Comparison

Four retrieval configurations were benchmarked on the exact same 29-question suite:

| Configuration | Precision@4/6 | Recall@K | MRR | Section Hit Rate | Abstention Gate Accuracy | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `dense_only_top4_no_dedup` | **0.970** | 1.000 | 1.000 | 0.960 | 0.931 | **25.53** |
| `dense_dedup_top4` | 0.880 | 1.000 | 1.000 | 0.960 | 0.9655 | 25.58 |
| `hybrid_dedup_top4_default` (Selected) | 0.880 | **1.000** | **1.000** | **1.000** | **1.000** | 48.39 |
| `hybrid_dedup_top6` | 0.8253 | 1.000 | 1.000 | **1.000** | **1.000** | 42.03 |

### Key Analytical Insight (Why `hybrid_dedup_top4_default` Won)
1. **Why Precision@4 dropped from 0.970 to 0.880 with deduplication — and why that is GOOD**:
   In the six supplied PDFs, Section 23 contains 100 FAQs where 10 core questions repeat 10 times (`Q001`..`Q091`). Without deduplication, `top_k=4` fills all 4 slots with identical clones of the same FAQ from the same PDF (artificially inflating Precision@4 to 0.970 while dropping `Section Hit Rate` to 0.960 because authoritative policy tables were crowded out!). Canonical deduplication sacrifices redundant FAQ clones in slots 3–4 to surface distinct policy sections (`1.000` Section Hit Rate).
2. **Why Hybrid Search Matters**:
   Adding pre-tokenized lexical overlap lifted `Section Hit Rate` from `0.960` to `1.000` (helping exact code/abbreviation lookups like `U69` and `FD`) and lifted `Abstention Gate Accuracy` to `1.000` at `~48 ms` average latency.
3. **Why `top_k=4` Beats `top_k=6`**:
   `top_k=6` achieves identical `Recall@K` (`1.000`) and `Section Hit Rate` (`1.000`) while adding lower-relevance noise (`Precision` drops from `0.880` to `0.8253`) and increasing LLM prompt token cost.

---

## 5. Known Limitations & Reproducing Full LLM Evaluation

1. **LLM Evaluation Pending API Key**: Run `python backend/app/evaluation/evaluate.py --with-llm` after setting `GEMINI_API_KEY` in `backend/.env` to measure live Gemini `numeric_preservation_rate`, `condition_preservation_rate`, `citation_accuracy`, and `avg_total_latency_ms`.
2. **Source PDF Numerical Anomalies**: Two source tables (`sample_4.pdf` row `SAV-OPS-403` showing `₹5,00,0` and `sample_5.pdf` Section 21 showing `₹1,00,0`) contain truncated comma formatting in the original PDF text streams. The ingestion pipeline preserves exact source digits rather than fabricating unverified numbers.
3. **In-Memory Session Store**: Conversation history is stored in bounded process memory; scaling horizontally across multiple backend workers would require Redis-backed session persistence.
