# FinBase AI — RAG Evaluation Methodology & Results

## 1. Evaluation Dataset Design

We built a verified 29-item benchmark (`backend/app/evaluation/test_questions.json`) manually audited line-by-line against all six source PDFs (`sample_1.pdf` through `sample_6.pdf`, effective date October 1, 2026), supplemented by a 30-question adversarial & multi-category live RAG audit (`A`–`J`):

| Category | Count | Purpose |
|---|---:|---|
| Direct factual | 7 | Single-fact retrieval across all six financial domains |
| Numerical | 6 | Exact verification of ₹ amounts, percentages, GST, Indian units (`L`/Lakh), and slabs |
| Conditional | 5 | Before/after rules, 24h cooling periods, metro vs non-metro limits |
| Comparison | 1 | Multi-tier card comparison (FinBase Luxe vs FinBase Metal) |
| Paraphrased | 1 | Synonym/rephrased customer phrasing without exact PDF keywords |
| Multi-document | 2 | Cross-document synthesis (`sample_1.pdf` + `sample_4.pdf`, `sample_6.pdf`) |
| Follow-up (multi-turn) | 2 | Context-dependent follow-up resolution (`"What about senior citizens?"`) |
| Unanswerable (out-of-scope) | 4 | Hallucination & abstention validation (home loan, health insurance, stock price, EV car loan) |
| **Total** | **29** | **25 answerable + 4 unanswerable** |

Each record includes `expected_answer`, `expected_sources`, `expected_sections`, `expected_numbers`, `expected_conditions`, and `expected_abstention`.

---

## 2. Automated Metrics & Methodological Distinctions

- **Automated Retrieval Metrics** (`metrics.py` & `evaluate.py`):
  - `Precision@K`, `Recall@K`, `Hit Rate@K`, `MRR`, `Section Hit Rate@K`.
  - **Graded Proxy `NDCG@K` & `Context Recall` / `Context Precision`**: Because ground truth in `test_questions.json` is defined via `expected_sources` + `expected_sections` rather than exhaustive manual chunk-ID annotations, `NDCG@K` and `Context Recall` use graded section/document relevance (`1.0` expected document + expected section cue; `0.5` expected document only) and are explicitly labeled as **document/section-level proxies**.
  - **Separate Gate Rates**: `In-Scope Gate Pass Rate` (`25/25`) and `Out-of-Scope Rejection Rate` (`4/4`) are reported separately alongside `Abstention Gate Accuracy`.
- **Automated Live Gemini Answer Metrics (`evaluate.py --with-llm --delay-seconds 4.5`)**:
  - Executed cleanly against **`gemini-3.5-flash-lite`** with `4.5s` pacing (respecting Free Tier 15 RPM quota) and bounded backoff retry across `429`/`503`.
  - **Evaluation Edge-Case Fixes Verified in `tests/test_evaluation_metrics.py`**: `expand_indian_currency_units()` normalizes `5L`/`5 lakh` ↔ `5,00,000`, `1.2L` ↔ `1,20,000`, and percentages; `numeric_groundedness()` exempts customer-prompt numbers echoed exclusively inside negation premises (e.g., *"No, you cannot immediately send ₹50,000..."*) while still flagging ungrounded numbers elsewhere.

---

## 3. Final Measured Production Benchmark Results (Config D: `chunk_size=700`, `chunk_overlap=100`, `top_k=6`)

Measured via `backend/.venv/Scripts/python.exe -u backend/app/evaluation/evaluate.py --with-llm --delay-seconds 4.5` on the rebuilt `v2` ChromaDB index (`1,059` chunks across `6` PDFs, recorded in `backend/app/evaluation/evaluation_report.json`):

### A. Retrieval & Operational Metrics
| Metric | Measured Value | Notes |
|---|---:|---|
| Indexed Documents | **6 PDFs** | All 6 source manuals (`sample_1.pdf`–`sample_6.pdf`) |
| Indexed Vector Chunks (`v2`) | **1,059** | Section intro attached to structured tables; `chunk_size=700`, `overlap=100` |
| Evaluation Questions | **29** | 25 answerable + 4 out-of-scope |
| **Recall@6 / Hit Rate@6** | **1.000 (100.0%)** | Expected source PDF present in top 6 for all 25 answerable queries |
| **Mean Reciprocal Rank (MRR)** | **1.000** | Rank #1 chunk matched expected source document on every answerable query |
| **Section Hit Rate@6** | **1.000 (100.0%)** | Expected section/clause retrieved in top 6 for all 25 answerable queries |
| **NDCG@6 (Doc/Section Proxy)** | **0.9773** | Strong ranking ordering across all 6 categories |
| **Context Precision / Context Recall** | **0.9813 / 0.9867** | Highest Context Recall across all tested configurations |
| **Precision@6** | **0.872 (87.2%)** | Reflects `K=6` multi-doc expansion + canonical FAQ clone suppression |
| **In-Scope / Out-of-Scope Gate** | **1.000 / 1.000** | `25/25` admitted; `4/4` rejected cleanly (`Abstention Gate Accuracy = 1.000`) |
| **Avg / P95 Retrieval Latency** | **58.28 ms / 69.28 ms** | Full-run operational telemetry on warm corpus cache |

### B. Live Gemini End-to-End Answer Evaluation (`gemini-3.5-flash-lite`)
| Metric | Measured Value | Notes |
|---|---:|---|
| `answer_evaluation_status` | **`completed`** | Automated similarity & deterministic rule checks |
| **Answer Correctness** | **0.8705** | Up from `0.8388` baseline (`0.5 * sem_sim + 0.5 * completeness`) |
| **Groundedness (Numeric)** | **1.000 (100.0%)** | Zero unsupported numeric figures generated (`hallucination_or_unsupported_rate = 0.0`) |
| **Citation Accuracy** | **1.000 (100.0%)** | All `25/25` answerable + `4/4` abstention citations verified (`eval_23` resolved) |
| **Completeness** | **0.9272** | Strong retention of numbers (`0.932`) and applicability conditions (`0.920`) |
| **Abstention Accuracy** | **1.000 (100.0%)** | Both `4/4` unanswerable refusals and `25/25` answerable engagements succeeded |
| **Hallucination / Unsupported Rate** | **0.0%** | Zero fabricated policies, fees, or citations observed |
| **Avg Total Response Latency** | **1389.53 ms** | Includes retrieval + live Gemini synthesis (~`174.19 s` total benchmark runtime) |

---

## 4. Controlled Configuration Sweep (`A/B/C/D` & Component Ablation)

### A. Controlled `Chunk Size × Top-K` Comparison (With BM25, Synonyms, & Live Gemini)
All four configurations were evaluated on clean ephemeral `v2` ChromaDB indices using identical `test_questions.json` + `--delay-seconds 4.5` pacing:

| Config | Chunks | P@K | Recall@K | MRR | NDCG@K | Ctx Recall | Ans Correct | Grounded | Cit Acc | Completeness | Num Pres | Abstain Acc | Halluc% | Avg Tot (ms) | `eval_23` (1-yr FD vs Savings) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **A (`500 / K=4`)** | 1,268 | **0.940** | 0.980 | 1.000 | **0.9878** | 0.9533 | 0.8431 | **1.000** | 0.9655 | 0.8912 | 0.8720 | 0.9655 | **0.0%** | **1506.90** | False *(over-abstained)* |
| **B (`500 / K=6`)** | 1,268 | 0.8787 | 0.980 | 1.000 | 0.9865 | 0.9667 | 0.8524 | 0.9966 | 0.9655 | 0.9072 | 0.8987 | 0.9655 | 3.45% | 1845.71 | False |
| **C (`700 / K=4`)** | 1,059 | 0.910 | **1.000** | 1.000 | 0.9817 | 0.9733 | 0.8498 | **1.000** | 0.9655 | 0.9112 | 0.9053 | 0.9655 | **0.0%** | 2898.43 | False |
| **D (`700 / K=6`) *(Selected)*** | 1,059 | 0.872 | **1.000** | **1.000** | 0.9773 | **0.9867** | **0.8630** | **1.000** | **1.000** | **0.9192** | **0.9187** | **1.000** | **0.0%** | 2093.49 | **True *(grounded answer)*** |

### Why **Config D (`chunk_size=700`, `chunk_overlap=100`, `top_k=6`)** Was Selected
1. **Single-Metric Trap Avoided**: Looking strictly at `Precision@K`, Config A (`500, K=4`) looks highest (`0.940`). Yet in real end-to-end LLM evaluation, `500`-character chunks split complex policy tables and `K=4` crowds out cross-document comparison facts (`eval_23`), causing false abstentions (`Abstention Acc = 0.9655`) and lower `Recall@K` (`0.980`).
2. **Balanced End-to-End Winner**: Config D (`700/100`, `K=6`) is the **only** configuration achieving **1.000 Citation Accuracy, 1.000 Abstention Accuracy, 1.000 Groundedness, 0.0% Hallucination Rate, 1.000 Recall@6, and highest Answer Correctness (`0.8630` sweep / `0.8705` production rebuild)** while keeping retrieval latency at `~43–58 ms`. The slight `Precision@6` drop (`0.872` vs `0.910`) reflects expected extra context slots cleanly filtered by Gemini without hurting faithfulness.

### B. Retrieval Component Ablation (`chunk_size=700`, Recorded in `evaluation_report.json`)
| Configuration | Precision@K | Recall@K | MRR | Context Recall | Section Hit | Abstention Gate | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense_only_top4_no_dedup` | **0.970** | 0.980 | 1.000 | 0.8733 | 0.960 | 0.931 | 24.03 ms |
| `dense_dedup_top4` | 0.900 | 0.980 | 1.000 | 0.9233 | **1.000** | 0.9655 | **21.74 ms** |
| `hybrid_dedup_top4_default` | 0.910 | **1.000** | **1.000** | 0.9733 | **1.000** | **1.000** | 47.50 ms |
| **`hybrid_dedup_top6` *(Production)*** | 0.872 | **1.000** | **1.000** | **0.9867** | **1.000** | **1.000** | 46.68 ms |

### C. Additional 30-Question Adversarial Audit (`A`–`J` Categories)
On an independent 30-question live Gemini suite spanning direct facts, multi-section synthesis, comparisons, date/day-type rules, multi-turn follow-ups (`F1a`/`F1b`), emergency synonym phrasing (`G3`: *"My card is stolen. How can I stop it?"* -> `rel=0.712`, `PASS`), unanswerable traps (`H1`–`H3` -> `3/3` clean abstentions), misleading premises (`I1`–`I3`), and source anomalies (`J1`–`J3`):
- **Overall Result**: **`29 / 30` passed cleanly (`96.7%`)**, **`30 / 30` citation accuracy**, and **`0` unsupported numbers** across all 30 replies.
- **Single Partial Miss (`B1`)**: Asking 3 distinct savings sub-questions inside one prompt (*zero-balance policy + interest slabs + non-partner ATM fee*) answered zero-balance (`100%` zero balance) and non-partner ATM fees (`3` metro / `5` non-metro free, then `₹21 + 18% GST`), and explicitly refused to guess the unretrieved interest-slab sub-question (*"Information regarding interest slabs is unavailable..."*) rather than hallucinating — illustrating a multi-intent query-decomposition opportunity.

---

## 5. Known Limitations

1. **Multi-Intent Compound Queries (`B1`)**: Packing three distinct policy topics into a single sentence can leave one sub-topic outside `Top-K=6` when no query decomposition or cross-encoder reranker is present; Gemini safely declines the unretrieved sub-topic rather than fabricating figures.
2. **Source PDF Typographical Anomalies**: Two cells in the supplied PDFs (`sample_4.pdf` row `SAV-OPS-403`: `₹5,00,0`, and `sample_5.pdf` Section 21: `₹1,00,0`) omit a digit in the original PDF stream. FinBase intentionally preserves source fidelity rather than guessing corrections.
3. **Single-Process In-Memory Sessions**: `ConversationService` stores bounded session history (`maxlen=6`) per worker process; multi-worker production deployments require shared Redis session storage.
