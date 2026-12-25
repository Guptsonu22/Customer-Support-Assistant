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

## 2. Fair Comparison Protocol, Telemetry & Distinctions

- **Strict Separation of Retrieval vs. Live LLM Evaluation**:
  - `evaluate_retrieval_only()` measures deterministic retrieval metrics (`Precision@K`, `Recall@K`, `Hit Rate@K`, `MRR`, `NDCG@K`, `Context Precision`, `Context Recall`, `Section Hit Rate@K`, `In-Scope` & `Out-of-Scope` gates, plus irrelevant-context chunk counts and char overhead) with zero LLM dependency.
  - `evaluate_end_to_end_llm()` evaluates live `gemini-3.5-flash-lite` generation (`temperature=0.1`, `SYSTEM_PROMPT` `sha256` prefix `631e94f63e597f4d`) with `4.5s` pacing and records `api_attempts`, `successful_requests`, `failed_requests`, `retry_attempts`, `rate_limit_429_errors`, `service_503_errors`, and `timeout_errors`.
- **Non-Contamination on Failed Requests**: Permanent Gemini `429`, `503`, or timeout errors are marked `excluded_from_success_metrics: true` (`api_failures_excluded_count`) and never counted as successful answers or valid abstentions.
- **Graded Proxy Metrics**: Because `test_questions.json` labels ground truth via `expected_sources` + `expected_sections` rather than exhaustive chunk-ID sets, `NDCG@K` and `Context Recall` use graded document/section relevance (`1.0` expected doc + section cue; `0.5` expected doc only) and are explicitly labeled as **document/section-level proxies**.
- **Evaluation Edge-Case Fixes (`tests/test_evaluation_metrics.py`)**: `expand_indian_currency_units()` normalizes `5L`/`5 lakh` ↔ `5,00,000`, `1.2L` ↔ `1,20,000`, and percentages; `numeric_groundedness()` exempts prompt-echoed numbers *only* inside negation premises.

---

## 3. Repeatable `3`-Trial Controlled `A/B/C/D` Comparison (`Chunk Size × Top-K`)

Executed via `backend/app/evaluation/run_phase4_experiment.py --base-trials 2 --max-trials 3 --delay-seconds 4.5` across isolated ChromaDB indices built from identical 6 PDFs, saving every configuration's complete results independently under `backend/app/evaluation/experiments/`:
- `backend/app/evaluation/experiments/config_A_chunk500_top4.json`
- `backend/app/evaluation/experiments/config_B_chunk500_top6.json`
- `backend/app/evaluation/experiments/config_C_chunk700_top4.json`
- `backend/app/evaluation/experiments/config_D_chunk700_top6.json`
- `backend/app/evaluation/experiments/phase4_comparison_summary.json`

Every config automatically ran a **3rd repetition (`Trial 3`)** under `_detect_instability()` (citation/abstention variance in A & D, latency spread `>=25%` in B & D, upstream retry telemetry in A, C, & D).

### A. Retrieval-Only Metrics & Irrelevant Context Introduction (`Top-K 4` vs. `Top-K 6`)
| Config | Chunks | P@K | Recall@K | MRR | NDCG@K | Context Precision | Context Recall | Section Hit | Gate Acc | Avg Returned | Avg Irrel / Q | Irrel Context Rate | Avg Tail Slots 5–6 Irrel | Avg Ctx Chars | Avg Ret (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A (`500 / K=4`)** | 1,268 | **0.940** | 0.980 | 1.000 | **0.9878** | **0.9967** | 0.9533 | 1.000 | 1.000 | 4.00 | **0.24** | **6.00%** | `0.00` | **1,976.7** | **65.67** |
| **B (`500 / K=6`)** | 1,268 | 0.8787 | 0.980 | 1.000 | 0.9865 | 0.9933 | 0.9667 | 1.000 | 1.000 | 5.84 | 0.72 | 12.33% | `0.48` *(26% of added)* | 2,717.4 | 166.96 |
| **C (`700 / K=4`)** | 1,059 | 0.910 | **1.000** | 1.000 | 0.9817 | **0.9967** | 0.9733 | 1.000 | 1.000 | 4.00 | 0.36 | 9.00% | `0.00` | 2,232.8 | 75.75 |
| **D (`700 / K=6`)** | 1,059 | 0.872 | **1.000** | **1.000** | 0.9773 | 0.9813 | **0.9867** | **1.000** | **1.000** | 5.68 | 0.76 | 13.38% | `0.40` *(24% of added)* | 3,052.6 | 76.32 |

### B. Multi-Trial Live Gemini Answer Quality & API Telemetry (`3` Trials / Config)
| Config | Trials | API Attempts (`Ok / Fail / Ret`) | Errors (`429 / 503 / TO`) | Answer Correctness (`mean ± std`) | Groundedness | Citation Acc (`mean`, range) | Abstention Acc (`mean`, range) | Completeness | Numeric Pres | Extraneous Cit Rate | Halluc% | Avg Total Latency (`mean`, range) |
|---|---:|---|---|---:|---:|---|---|---:|---:|---:|---:|---|
| **A (`500 / K=4`)** | 3 | `76` (`75 / 0 / 1`) | `0 / 1 / 0` | `0.8187 ± 0.0162` | **1.000** | `0.9425` (`0.931–0.9655`) | `0.9425` | `0.8805` | `0.8542` | `8.0%` | **0.0%** | **1750.2 ms** (`1653–1808`) |
| **B (`500 / K=6`)** | 3 | `75` (`75 / 0 / 0`) | `0 / 0 / 0` | **`0.8533 ± 0.0022`** | **1.000** | `0.9655` (`0.9655`) | `0.9655` | **0.9139** | **0.9098** | `8.0%` | **0.0%** | `2332.3 ms` (`1620–3183`) |
| **C (`700 / K=4`)** | 3 | `76` (`75 / 0 / 1`) | `0 / 1 / 0` | `0.8499 ± 0.0052` | **1.000** | `0.9655` (`0.9655`) | `0.9655` | `0.9072` | `0.8987` | **4.0%** | **0.0%** | `3235.1 ms` (`3138–3303`) |
| **D (`700 / K=6`)** | 3 | `78` (`75 / 1* / 3`) | `1 / 1 / 1` | **`0.8532 ± 0.0031`** | **1.000** | **`0.9770`** (`0.9655–1.000`) | **`0.9770`** | `0.9125` | `0.9076` | **4.0%** | **0.0%** | `3013.7 ms` (`2630–3594`) |

*\*All `75/75` answerable LLM requests per config succeeded with `api_failures_excluded_count = 0`; Config D's single logged failure (`504` timeout in Trial 1) recovered cleanly on outer retry.*

### C. Why Config D (`chunk_size=700`, `chunk_overlap=100`, `top_k=6`) Won
1. **Single-Metric Precision@K Is Misleading**: Config A (`500 / K=4`) scored highest on `Precision@4` (`0.940`), yet suffered the lowest `Answer Correctness` (`0.8187`), lowest `Citation Accuracy` (`0.9425`), and lower `Recall@4` (`0.980`) across repeated trials.
2. **Additional Chunks Do Not Degrade Grounding**: While `Top-K=6` increased off-document slots (`0.40–0.48` chunks/query in positions 5–6), backend relevance filtering kept `Extraneous Citation Rate` identical (`4.0%` for C & D vs `8.0%` for `500`-char A & B) with `0.0%` hallucinations.
3. **Best Multi-Metric Balance**: Config D delivers `1.000` Recall@6, `1.000` MRR, `0.9867` Context Recall (highest), `0.9770` mean Citation Accuracy (highest, resolving cross-doc `eval_23` in Trial 1), `0.9770` Abstention Accuracy (highest), `0.8532` mean Answer Correctness (effectively tied with B at `0.8533`), half B's extraneous citations (`4%` vs `8%`), and `>2×` faster retrieval latency than B (`76.32 ms` vs `166.96 ms`).

---

## 4. Saved Completed Production Benchmark vs. Post-Rebuild Verification

### A. Completed Config D Run (`backend/app/evaluation/evaluation_report.json`)
Recorded prior to hitting Gemini's daily Free Tier cap on the identical `1,059`-chunk Config D architecture (`answer_evaluation_status = "completed"`):
- **Retrieval (`29` questions)**: `Precision@6=0.872`, `Recall@6=1.000`, `MRR=1.000`, `NDCG@6=0.9773`, `Context Precision=0.9813`, `Context Recall=0.9867`, `Section Hit Rate=1.000`, `Abstention Gate Accuracy=1.000`, `Avg Retrieval=58.28 ms` (`p95=69.28 ms`).
- **Live Gemini Answers (`gemini-3.5-flash-lite`)**: `Answer Correctness=0.8705`, `Groundedness=1.000`, `Citation Accuracy=1.000`, `Completeness=0.9272`, `Numeric Preservation=0.932`, `Condition Preservation=0.920`, `Abstention Accuracy=1.000`, `Hallucination Rate=0.0%`, `Avg Total Latency=1389.53 ms`.

### B. Latest Post-Rebuild Status & Exhausted Gemini Free Tier Quota Notice
- Rebuilt `backend/vector_store/` using `scripts/ingest.py --force` (**`1,059` chunks**, `"index_version": "2"`, `MISSING_META: 0`).
- Deterministic post-rebuild retrieval check passed identically (`Recall@6=1.000`, `MRR=1.000`, `Context Recall=0.9867`, `Abstention Gate=1.000`).
- **Exhausted Daily Quota Attempt**: Following the 12-trial A/B/C/D run (`~305` attempts) stacked onto earlier runs, a subsequent `evaluate.py --with-llm` refresh failed with **`429 RESOURCE_EXHAUSTED` (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, limit `500`/day, `retryDelay: 68631s`)** alongside transient `ReadError`/`ConnectError`. We halted that redundant run so [evaluation_report.json](evaluation_report.json) stays preserved with the completed Config D results rather than being overwritten by a quota-exhausted run.
- Live UI browser checks after rebuild confirmed `HTTP 200` on out-of-scope abstention (`768 ms`, `0` citations) and clean retryable `HTTP 429` error handling (`llm_rate_limited`, `retry-after: 16`) on live in-scope chat while daily quota resets.

### C. Retrieval Component Ablation & 30-Question Adversarial Audit (`A`–`J`)
| Configuration | P@K | Recall@K | MRR | Context Recall | Section Hit | Abstention Gate | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense_only_top4_no_dedup` | **0.970** | 0.980 | 1.000 | 0.8733 | 0.960 | 0.931 | 24.03 ms |
| `dense_dedup_top4` | 0.900 | 0.980 | 1.000 | 0.9233 | **1.000** | 0.9655 | **21.74 ms** |
| `hybrid_dedup_top4_default` | 0.910 | **1.000** | **1.000** | 0.9733 | **1.000** | **1.000** | 47.50 ms |
| **`hybrid_dedup_top6` *(Production)*** | 0.872 | **1.000** | **1.000** | **0.9867** | **1.000** | **1.000** | 46.68 ms |

On the 30-question live audit (`A`–`J`), **`29 / 30` passed cleanly (`96.7%`)** with `30/30` citation accuracy and `0` unsupported numbers (`G3` stolen-card synonym test passed at `rel=0.712`; only compound 3-part `B1` gave `0.67` coverage by safely declining the unretrieved interest slab).

---

## 5. Known Limitations

1. **Gemini Free Tier 500 RPD Ceiling**: Free Tier enforces `15` RPM and `500` RPD (`gemini-3.5-flash-lite`); heavy multi-trial evaluation sweeps exhaust daily quota and trigger clean `HTTP 429` + `Retry-After` responses until quota resets or billing is enabled.
2. **Multi-Intent Compound Queries (`B1`)**: Packing three distinct sub-questions into one prompt can leave one sub-topic outside `Top-K=6` without query decomposition or a cross-encoder reranker; Gemini abstains on the missing sub-topic rather than guessing.
3. **Source PDF Typographical Anomalies**: `sample_4.pdf` row `SAV-OPS-403` (`₹5,00,0`) and `sample_5.pdf` Section 21 (`₹1,00,0`) omit a digit in the source streams; FinBase preserves verbatim digits rather than fabricating unverified corrections.
4. **Single-Process In-Memory Sessions**: `ConversationService` (`deque(maxlen=6)`) lives per worker process; horizontal scaling requires shared Redis storage.
