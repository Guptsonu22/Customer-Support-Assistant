import {
  Banknote,
  CreditCard,
  Database,
  FileCheck2,
  Landmark,
  Layers,
  MessageSquarePlus,
  PiggyBank,
  Smartphone,
  Trash2,
  X,
} from 'lucide-react';
import { useEffect } from 'react';

const PRODUCT_CATEGORIES = [
  { label: 'All Products', icon: Layers, doc: 'All 6 PDFs' },
  { label: 'Fixed Deposits & Wealth', icon: PiggyBank, doc: 'sample_1.pdf' },
  { label: 'UPI & Payments', icon: Smartphone, doc: 'sample_2.pdf' },
  { label: 'Credit Cards', icon: CreditCard, doc: 'sample_3.pdf' },
  { label: 'Savings Accounts', icon: Landmark, doc: 'sample_4.pdf' },
  { label: 'Personal Loans', icon: Banknote, doc: 'sample_5.pdf' },
  { label: 'KYC & Security', icon: FileCheck2, doc: 'sample_6.pdf' },
];

export default function Sidebar({
  isOpen,
  onClose,
  sessions,
  activeSessionId,
  selectedCategory,
  onSelectCategory,
  onNewConversation,
  onSelectConversation,
  onClearChat,
  health,
  documentsInfo,
}) {
  const indexedDocs = documentsInfo?.total_documents ?? health?.indexed_documents ?? 0;
  const indexedChunks = documentsInfo?.total_chunks ?? health?.indexed_chunks ?? 0;

  useEffect(() => {
    if (!isOpen) return undefined;
    const handleKeyDown = (event) => {
      if (event.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onClose]);

  return (
    <>
      {isOpen && (
        <div
          className="fixed inset-0 z-30 bg-slate-900/40 backdrop-blur-[1px] lg:hidden"
          onClick={onClose}
          role="presentation"
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-72 flex-col border-r border-slate-200 bg-white transition-transform duration-200 ease-out lg:static lg:translate-x-0 ${
          isOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        {/* FinBase Brand Header */}
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-slate-900 text-teal-400 shadow-sm">
              <svg viewBox="0 0 24 24" className="h-5 w-5" fill="none" stroke="currentColor" strokeWidth="2.2">
                <path d="M4 19h16M4 15l4-4 4 3 8-8" strokeLinecap="round" strokeLinejoin="round" />
                <circle cx="20" cy="6" r="1.5" fill="currentColor" />
              </svg>
            </div>
            <div>
              <span className="font-display text-base font-bold tracking-tight text-slate-900">
                FinBase <span className="text-teal-600">AI</span>
              </span>
              <p className="text-[11px] font-medium text-slate-500">Customer Policy Desk</p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close sidebar"
            className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-lg text-slate-400 transition hover:bg-slate-100 hover:text-slate-600 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-600 lg:hidden"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* New Conversation CTA */}
        <div className="p-4">
          <button
            type="button"
            onClick={() => {
              onNewConversation();
              onClose();
            }}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-slate-900 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-slate-800 active:scale-[0.99]"
          >
            <MessageSquarePlus className="h-4 w-4 text-teal-400" />
            New Conversation
          </button>
        </div>

        {/* Scrollable Navigation */}
        <div className="flex-1 space-y-6 overflow-y-auto px-3 pb-4">
          {/* Knowledge Domain Filters */}
          <div>
            <p className="px-2 pb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Policy Domains
            </p>
            <nav className="space-y-1" aria-label="Knowledge Base Domains">
              {PRODUCT_CATEGORIES.map(({ label, icon: Icon, doc }) => {
                const active = selectedCategory === label;
                return (
                  <button
                    key={label}
                    type="button"
                    onClick={() => {
                      onSelectCategory(label);
                      onClose();
                    }}
                    className={`flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left text-xs transition ${
                      active
                        ? 'bg-teal-50 font-semibold text-teal-900 ring-1 ring-teal-600/20'
                        : 'font-medium text-slate-600 hover:bg-slate-50 hover:text-slate-900'
                    }`}
                  >
                    <span className="flex items-center gap-2.5 truncate">
                      <Icon className={`h-4 w-4 shrink-0 ${active ? 'text-teal-600' : 'text-slate-400'}`} />
                      <span className="truncate">{label}</span>
                    </span>
                    <span className="font-mono text-[10px] text-slate-400">{doc}</span>
                  </button>
                );
              })}
            </nav>
          </div>

          {/* Conversation History */}
          <div>
            <div className="flex items-center justify-between px-2 pb-2">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Recent Sessions
              </p>
              <button
                type="button"
                onClick={onClearChat}
                className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-500 transition hover:text-rose-600"
                title="Clear current conversation"
              >
                <Trash2 className="h-3 w-3" />
                Clear Chat
              </button>
            </div>
            <div className="space-y-1">
              {sessions.map((session) => {
                const isCurrent = session.id === activeSessionId;
                return (
                  <button
                    key={session.id}
                    type="button"
                    onClick={() => {
                      onSelectConversation(session.id);
                      onClose();
                    }}
                    className={`flex w-full flex-col rounded-lg px-2.5 py-2 text-left transition ${
                      isCurrent
                        ? 'bg-slate-100 font-semibold text-slate-900'
                        : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900'
                    }`}
                  >
                    <span className="truncate text-xs">{session.title || 'New Conversation'}</span>
                    <span className="mt-0.5 text-[10px] text-slate-400">
                      {session.messages.length} {session.messages.length === 1 ? 'message' : 'messages'}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Knowledge Base Status Card */}
        <div className="border-t border-slate-200 bg-slate-50/70 p-4">
          <div className="rounded-xl border border-slate-200/80 bg-white p-3 shadow-2xs">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-xs font-semibold text-slate-800">
                <Database className="h-3.5 w-3.5 text-teal-600" />
                Knowledge Base
              </span>
              <span
                className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                  indexedChunks > 0
                    ? 'bg-emerald-50 text-emerald-700'
                    : 'bg-amber-50 text-amber-700'
                }`}
              >
                {indexedChunks > 0 ? 'Indexed' : 'Pending'}
              </span>
            </div>
            <div className="mt-2 grid grid-cols-2 gap-2 text-[11px] text-slate-500">
              <div>
                <p className="text-slate-400">Documents</p>
                <p className="font-mono font-semibold text-slate-800">{indexedDocs} / 6 PDFs</p>
              </div>
              <div>
                <p className="text-slate-400">Vector Chunks</p>
                <p className="font-mono font-semibold text-slate-800">{indexedChunks}</p>
              </div>
            </div>
            <p className="mt-2 border-t border-slate-100 pt-2 font-mono text-[10px] text-slate-400">
              ChromaDB · all-MiniLM-L6-v2
            </p>
          </div>
        </div>
      </aside>
    </>
  );
}
