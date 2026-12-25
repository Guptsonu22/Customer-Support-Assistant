# UI/UX Design Brief — FinBase AI Customer Support Assistant

**Document Version:** 1.0  
**Implemented Styles & Components:** `frontend/index.html`, `frontend/src/index.css`, `frontend/src/components/*`  

---

## 1. Aesthetic Direction & UX Principles

- **Design Stance**: **Refined FinTech Utilitarian SaaS** — modeled after modern banking compliance desks and developer-grade financial tooling rather than generic consumer chat widgets.
- **Core UX Principles**:
  1. **Trust & Transparency First**: Never hide whether an answer is verified or unavailable. Visually separate `Grounded in FinBase Policy` (emerald) from `Information Not Found in Knowledge Base` (amber) and system errors (rose).
  2. **Auditable Depth on Demand**: Keep answers scannable at first glance with compact source pills, while letting customers and reviewers expand full policy citations, match scores, effective dates, and excerpts in one click.
  3. **Zero Static/Mocked Fallbacks**: Every status indicator (`Live RAG Ready`, `API Key Pending`, `6 / 6 PDFs`, `970` Vector Chunks) and answer reflects live backend state.

---

## 2. Color Palette

Defined via CSS custom properties (`src/index.css`) and Tailwind v4 utilities:

| Role | Token / Hex | Usage |
|---|---|---|
| **App Background** | `--finbase-bg` / `#F8FAFC` (`slate-50`) | Main scrollable chat canvas and diagnostics cards |
| **Primary Surface** | `--finbase-surface` / `#FFFFFF` (`white`) | Sidebar, sticky header, assistant answer cards, welcome card, modal |
| **Primary Ink (Navy)** | `--finbase-navy` / `#0B1F3A` (`slate-900`) | Headings, primary copy, user message bubbles, active CTA button |
| **Primary Brand Accent (Teal)** | `--finbase-teal` / `#0D9488` (`teal-600`) | Send button, AI avatar badge, active domain border/text, citation blockquotes, bullet dots |
| **Dark Teal Hover** | `--finbase-teal-dark` / `#0F766E` (`teal-700`) | Interactive hover state on Send CTA |
| **Grounded / Healthy Status** | `#ECFDF5` / `#065F46` (`emerald-50` / `emerald-800`) | `Live RAG Ready`, `Indexed`, `Grounded in FinBase Policy` badges |
| **Abstention / Pending Key** | `#FFFBEB` / `#78350F` (`amber-50` / `amber-900`) | `API Key Pending`, `Information Not Found in Knowledge Base` card |
| **Error Alert** | `#FFF1F2` / `#881337` (`rose-50` / `rose-900`) | `ErrorMessage.jsx` API/network error banner |
| **Borders & Dividers** | `#E2E8F0` / `#CBD5E1` (`slate-200` / `slate-300`) | Crisp 1px structural framing |

---

## 3. Typography

Loaded cleanly in `frontend/index.html`:

- **Display & Headings (`--font-display`)**: `Plus Jakarta Sans` (`600`, `700`, `800`) — geometric, authoritative headings (`FinBase AI Assistant`, `Welcome to FinBase Customer Support`).
- **Body & Conversational Copy**: `DM Sans` (`400`–`700`) — high legibility for financial terms, slabs, and multi-line policy answers.
- **Technical & Financial Identifiers (`font-mono`)**: `JetBrains Mono` (`400`, `500`, `600`) — used for source filenames (`sample_5.pdf`), policy codes (`FB-POL-PL-2026-V4`), chunk counters (`970`), relevance percentages (`88.0%`), and latency readouts (`51.28 ms`).

---

## 4. Layout & Spatial Architecture

- **Desktop Viewport (`>= 1024px`)**:
  - Locked `h-screen w-full overflow-hidden` split layout so scrolling happens strictly inside the chat stream and sidebar lists.
  - **Left Sidebar (`w-72`, 288px)**: Brand lockup -> primary `New Conversation` dark-navy button -> scrollable `POLICY DOMAINS` & `RECENT SESSIONS` -> pinned `Knowledge Base` status card at bottom.
  - **Main Workspace (`flex-1 min-w-0`)**: Sticky `Header` -> scrollable `ChatWindow` (`max-w-4xl mx-auto`) -> pinned `ChatInput` (`max-w-4xl mx-auto`) with institutional disclaimer footer.
- **Mobile & Tablet (`< 1024px`)**:
  - Sidebar collapses off-canvas and opens via the header hamburger button with a dimmed backdrop (`bg-slate-900/40`).
  - Suggested question cards collapse from 2 columns (`sm:grid-cols-2`) to 1 column; header badges hide non-essential labels (`hidden sm:inline`) to prevent crowding.

---

## 5. Component & Card Styling Standards

- **Cards & Containers**: `rounded-2xl` on primary containers (welcome panel, composer, modal, chat cards) and `rounded-xl` on sub-cards (suggested question tiles, expanded citations, KB cards), with subtle `shadow-2xs` / `shadow-xs` and `1px` `slate-200` borders.
- **Buttons**:
  - Primary CTA (`New Conversation`, `Send`): solid `slate-900` or `teal-600`, crisp hover darkening, `disabled:bg-slate-300` when blank/loading.
  - Domain Nav Pills: left-aligned icon + domain label + right-aligned monospace PDF reference (`sample_1.pdf`), highlighted in `bg-teal-50 ring-1 ring-teal-600/20` when active.
- **KB & Eval Diagnostics Modal**:
  - Centered `max-w-3xl` overlay with 2-column grid of indexed PDF cards (category, chunk count, filename, document code, pages, effective date) above a 4-card KPI strip (`Precision@4`, `Recall@4`, `MRR`, `Avg Retrieval`).

---

## 6. Accessibility & Interaction Polish

- Semantic landmarks (`<aside>`, `<main>`, `<header>`, `<nav aria-label="...">`, `<article>`, `role="dialog" aria-modal="true"`, `role="alert"`, `role="status"`).
- `aria-expanded` on expandable citation toggles and `aria-label` on icon-only buttons (`Open navigation menu`, `Close sidebar`, `Dismiss error`, `Send message`).
- Auto-scroll to latest message/loading/error indicator via `bottomRef.current.scrollIntoView({ behavior: 'smooth' })`.
