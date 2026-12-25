# Product Requirements Document (PRD) — FinBase AI Customer Support Assistant

**Document Version:** 1.0  
**Project Name:** FinBase AI Customer Support Assistant  
**Context:** ARTH – Python Full Stack Developer Hiring Assignment  

---

## 1. App Overview & One-Line Pitch

**App Name:** FinBase AI Customer Support Assistant  
**One-Line Idea:** A Retrieval-Augmented Generation (RAG) FinTech customer support assistant that answers financial product and policy questions strictly from six official FinBase knowledge-base PDFs with verifiable citations and zero hallucination.

---

## 2. Target Users

| Persona | Description | Primary Needs |
|---|---|---|
| **Primary: FinBase Retail Customers** | Existing or prospective FinBase users inquiring about Fixed Deposits, Wealth products (Mutual Funds/SIP, Digital Gold), UPI & Settlements, Credit Cards (Neo, Luxe, Metal), Digital Savings Accounts, Personal Loans, and KYC/Security policies. | Fast, accurate, jargon-free answers preserving exact `₹` amounts, percentages, GST clauses, eligibility criteria, and day-type rules (`business days` vs `calendar days`). |
| **Secondary: Hiring Reviewers & QA Evaluators** | Technical reviewers evaluating RAG architecture, retrieval precision, hallucination prevention, citation fidelity, and UI/UX usability. | Inspectable source citations (filename, page, section, policy code, excerpt), transparent retrieval diagnostics, reproducible evaluation metrics, and clear refusal behavior on unsupported queries. |
| **Tertiary: Knowledge Base Administrator** | Internal operator maintaining updated FinBase policy PDFs. | Incremental document re-indexing (`scripts/ingest.py` or protected `POST /api/ingest`) that avoids redundant embedding of unchanged files. |

---

## 3. Problem Statement

Generic LLM chatbots rely on parametric pretrained weights and routinely fail in regulated FinTech customer support by:
1. Inventing interest rates, fees, minimum balances, or loan products that the institution does not offer (e.g., conflating Personal Loans with 30-year Home Loans).
2. Omitting critical applicability conditions (`prior to 24 months` vs `after 24 months`, `18% GST extra`, `7-day minimum FD holding rule`).
3. Confusing `business/working days` with `calendar days`.
4. Returning unverified claims without auditable references to official policy documents.

FinBase AI solves this by grounding every response strictly in the six supplied FinBase knowledge-base PDFs (`sample_1.pdf` through `sample_6.pdf`, effective October 1, 2026) and deterministically abstaining when supporting policy context is absent.

---

## 4. Core Features

1. **Six-Domain Financial PDF Ingestion**: Loads, cleans, and indexes all six official PDFs (`Fixed Deposits & Wealth`, `UPI & Payments`, `Credit Cards`, `Savings Accounts`, `Personal Loans`, `KYC & Security`) with SHA-256 change tracking.
2. **Financial Table & Currency Integrity**: Repairs PDF font-corrupted `₹` glyphs (`ZapfDingbats` -> `₹`), propagates column headers across multi-page split tables, and formats every table row with header-bound key-value pairs.
3. **Hybrid Semantic + Lexical Retrieval with Deduplication**: Combines local `all-MiniLM-L6-v2` cosine similarity with lexical matching for exact banking codes (`U69`, `15G`, `15H`, `2FA`) and suppresses repetitive FAQ clones so authoritative policy clauses and tables surface in `top_k=4`.
4. **Grounded LLM Answering & Hallucination Prevention**: Enforces a 13-rule grounding system prompt (`temperature=0.1`) alongside pre-generation relevance and product-coverage abstention gates.
5. **Auditable Source Citations**: Attaches verified metadata (`document`, `document_category`, `document_code`, `effective_date`, `section`, `page`, `policy_reference`, `excerpt`, `relevance_score`) generated strictly by the backend—never by the LLM.
6. **Multi-Turn Follow-Up Support**: Maintains bounded session conversation history and rewrites referential follow-up queries (e.g., *"What about senior citizens?"*) so follow-up retrieval stays grounded.
7. **Customer Support UI & Diagnostics**: Modern FinTech React interface with domain filtering, 6 suggested starter questions, expandable citation cards, grounded/unavailable badges, and a **KB & Eval** modal.
8. **Reproducible RAG Evaluation Suite**: Automated 29-question benchmark (`test_questions.json`) covering direct factual, numerical, conditional, comparison, paraphrased, multi-document, follow-up, and unanswerable queries.

---

## 5. User Roles

- **Customer (Unauthenticated Web User)**: Asks questions, filters optional policy domains, views grounded answers and expandable citations, switches or resets conversation sessions, and inspects indexed KB/evaluation summaries.
- **Administrator (Token-Authorized Operator)**: Triggers incremental or forced knowledge-base re-ingestion via CLI (`scripts/ingest.py`) or `POST /api/ingest` with `X-Admin-Token`.

---

## 6. User Stories

1. **Product Policy Inquiry**: *As a FinBase customer*, I want to ask about minimum FD amounts, savings interest slabs, or credit card fees and receive exact `₹` values, percentages, and GST rules so I make accurate financial decisions.
2. **Citation Verification**: *As a cautious customer or reviewer*, I want to expand the cited policy sources under an answer to see the exact PDF filename, page number, section heading, effective date, and source excerpt.
3. **Conditional & Multi-Tier Clarity**: *As a personal loan borrower*, I want foreclosure charges explained with all conditions preserved (`6-month` lock-in, `3%` before `24 months`, `1.5%` after `24 months`, `+ 18% GST`) so I am not surprised by hidden charges.
4. **Follow-Up Conversation**: *As a user asking follow-up questions*, I want to ask *"What about senior citizens?"* after asking about a 1-year FD and receive the `8.00% p.a.` senior citizen rate without re-typing the full context.
5. **Safe Abstention**: *As a user asking about an unsupported service (e.g., a 30-year home loan or health insurance)*, I want the assistant to clearly state that the information is unavailable in the FinBase knowledge base rather than guessing.
6. **Domain Filtering & Reset**: *As a support user*, I want to switch between searching all 6 PDFs or narrowing to one domain, start a new conversation, or clear chat history at any time.

---

## 7. Success Metrics

Measured via `backend/app/evaluation/evaluate.py` across 29 verified questions (25 answerable, 4 unanswerable):

| Metric | Target | Verified Baseline (Measured Retrieval) |
|---|---|---|
| **Recall@4** | >= 0.90 | **1.000 (100.0%)** |
| **Mean Reciprocal Rank (MRR)** | >= 0.85 | **1.000** |
| **Section Hit Rate@4** | >= 0.90 | **1.000 (100.0%)** |
| **Abstention Gate Accuracy** | >= 0.90 | **1.000 (100.0% — 25/25 in-scope, 4/4 out-of-scope)** |
| **Retrieval Latency (Avg)** | < 200 ms | **51.28 ms** (`P95: 75.18 ms`) |
| **Automated Test Pass Rate** | 100% | **20/20 backend Pytest + 4/4 frontend Vitest** |
| **LLM Numeric / Citation Fidelity** | 100% when API key active | Automated checks ready (`--with-llm` with `GEMINI_API_KEY`) |

---

## 8. MVP Scope (Version 1 — Implemented)

- Offline PDF ingestion, table extraction, currency repair, and persistent ChromaDB storage for all 6 supplied PDFs.
- FastAPI backend exposing `/health`, `/api/chat`, `/api/chat/reset`, `/api/documents`, `/api/evaluation`, `/api/evaluation/run`, and `/api/ingest`.
- React + Vite + Tailwind CSS responsive customer support web app.
- Bounded in-memory multi-turn conversation memory and follow-up query rewriting.
- Automated 29-question retrieval & configuration benchmark plus unit/API/UI test suites.
- Render and Vercel deployment blueprints plus documentation and 5-minute demo script.

---

## 9. Features Excluded from Version 1 (Future Roadmap)

- Authenticated customer account lookups (live balances, transaction statuses, or personalized loan eligibility).
- User login/registration, OAuth, or RBAC dashboards for customer accounts.
- Distributed Redis session persistence across multiple backend replicas.
- Server-Sent Events (SSE) token streaming during LLM generation.
- Cross-encoder neural reranking (`bge-reranker-base`) and multi-language (Hindi/regional) support.
