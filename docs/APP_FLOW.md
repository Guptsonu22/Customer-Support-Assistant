# App Flow Document — FinBase AI Customer Support Assistant

**Document Version:** 1.0  
**Related Components:** `frontend/src/pages/Home.jsx`, `frontend/src/hooks/useChat.js`, `frontend/src/components/*`  

---

## 1. Screens & Modals Overview

1. **Primary Support Workspace (`Home.jsx`)**:
   - Persistent Left Sidebar (`Sidebar.jsx`, slide-over drawer on `< 1024px` viewports)
   - Sticky Top Header (`Header.jsx`)
   - Scrollable Chat & Welcome Pane (`ChatWindow.jsx`)
   - Fixed Bottom Message Composer (`ChatInput.jsx`)
2. **Knowledge Base & Evaluation Diagnostics Modal (`InspectorModal` inside `Home.jsx`)**:
   - Triggered via the `KB & Eval` button in `Header.jsx`
   - Displays all 6 indexed PDF documents (`document_code`, `effective_date`, `page_count`, `chunk_count`) and saved evaluation metrics (`Precision@4`, `Recall@4`, `MRR`, `Avg Retrieval` latency).

---

## 2. Initial Load & System Sync Flow

1. User opens the web application (`/`).
2. `useChat.js` initializes or restores recent conversation sessions from `localStorage` (`finbase_ai_sessions_v1`) and selects the active session.
3. On mount, `refreshSystemStatus()` triggers parallel calls to:
   - `GET /health` -> updates header status pill:
     - Backend reachable + `llm_configured: true` -> Emerald `"Live RAG Ready"`
     - Backend reachable + `llm_configured: false` -> Amber `"API Key Pending"`
     - Backend unreachable -> Rose `"Offline"`
   - `GET /api/documents` -> populates Sidebar Knowledge Base status card (`6 / 6 PDFs`, `970` Vector Chunks).
   - `GET /api/evaluation` -> populates `KB & Eval` modal if `evaluation_report.json` exists.

---

## 3. Complete User Journey & Navigation Flows

### A. Empty State (New Conversation)
- Displayed whenever `activeSession.messages.length === 0`.
- Shows the **Welcome to FinBase Customer Support** card explaining the six covered financial domains and grounding guarantees.
- Displays **6 Suggested Financial Questions** (`SuggestedQuestions.jsx`):
  1. `What is the minimum FD deposit amount?` (Fixed Deposits & Wealth)
  2. `What happens when a UPI payment fails?` (UPI & Payments)
  3. `What are the credit card cashback benefits?` (Credit Cards)
  4. `What is the savings account interest rate?` (Savings Accounts)
  5. `What are personal loan foreclosure charges?` (Personal Loans)
  6. `Which documents are accepted for KYC?` (KYC & Security)
- **Action**: Clicking any card immediately sends that question via `sendMessage(question)` (disabled while `isLoading === true`).

### B. Submitting Questions & Multi-Turn Follow-Ups
- **Input Control (`ChatInput.jsx`)**:
  - Typing into the `<textarea>` enables the **Send** button.
  - Pressing `Enter` (without `Shift`) or clicking **Send** triggers `sendMessage(value)` and clears the textarea. `Shift + Enter` inserts a newline.
  - Placeholder dynamically reflects active scope (`"Ask about FD rates..."` vs `"Ask a question about Credit Cards..."`).
- **Optimistic UI + Loading State (`LoadingIndicator.jsx`)**:
  - Appends the user message bubble (`bg-slate-900 text-white`) immediately.
  - Updates session title in Sidebar from the first user message (truncated cleanly at 42 chars).
  - Displays animated FinBase `FB` indicator (`"Retrieving FinBase policy context & verifying citations..."`).
- **Follow-Up Flow**:
  - Subsequent messages in the same session send the same `conversationId` to `POST /api/chat`.
  - Backend `ConversationService` detects referential follow-ups (e.g., *"What about senior citizens?"*), rewrites the retrieval query with prior session context, fetches fresh ChromaDB chunks, and returns a newly grounded answer.

### C. Response States (Success States)
1. **Grounded Answer (`grounded: true`)**:
   - Displays emerald badge: `Grounded in FinBase Policy` + total response latency (`ms`).
   - Renders answer paragraphs and bullet points clearly.
   - Renders `SourceReferences.jsx` below the answer:
     - **Collapsed (default)**: Shows clickable compact pills (`sample_5.pdf · p.3 · Section 6.2`).
     - **Expanded (on click)**: Expands full citation cards showing filename, category, page number, relevance match %, section heading, policy reference, document code, effective date, and verbatim excerpt blockquote.
2. **Unsupported / Out-of-Scope Abstention (`grounded: false`)**:
   - Triggered when retrieval relevance falls below `0.52`, a requested product is absent (e.g., `"Does FinBase offer a 30-year home loan?"`), or the LLM determines context does not support the query.
   - Styled with an amber warning border and badge: `Information Not Found in Knowledge Base`.
   - Displays the safe abstention message advising the customer to contact FinBase customer support, with **zero source citation cards**.

### D. Error States & Recovery
- Triggered when `POST /api/chat` returns HTTP `503` (missing `GEMINI_API_KEY`), `504` (timeout), `502` (provider error), or `Network Error` (backend offline).
- Renders `ErrorMessage.jsx` (`role="alert"`) displaying the sanitized detail message from the backend.
- **Button Actions**:
  - **Retry**: Removes the trailing failed user bubble and re-submits `lastFailedQuestion`.
  - **Dismiss (`X`)**: Closes the error banner.

### E. Sidebar Navigation, Domain Filtering & Session Controls
- **New Conversation**: Prepends a fresh empty session (up to 15 stored in `localStorage`) and resets errors.
- **Policy Domains (7 items)**: Clicking `All Products` or any of the 6 PDF domains updates `selectedCategory` (reflected in Header `Scope:` text) and closes the mobile drawer. `All Products` sends `category_filter: undefined` so cross-document queries search all 6 PDFs.
- **Recent Sessions**: Clicking any stored session switches the active chat thread immediately.
- **Clear Chat**: Calls `POST /api/chat/reset` for the active `conversation_id`, clears local messages for that session, and returns to the welcome/suggested-questions empty state.

### F. Mobile Responsive Flow (`< 1024px`)
- Sidebar hides off-canvas (`-translate-x-full`).
- Tapping the top-left hamburger button (`Open navigation menu`) opens the sidebar drawer with a translucent backdrop; tapping the backdrop, close `X`, a domain, or `New Conversation` closes the drawer cleanly.

### G. Auth / Upgrade Flows
- **Customer Auth / Payment Flows**: Intentionally omitted in Version 1 (public FinBase policy support assistant).
- **Admin Ingestion Auth**: Handled via CLI (`scripts/ingest.py`) or `X-Admin-Token` header on `POST /api/ingest`, without a public UI trigger.
