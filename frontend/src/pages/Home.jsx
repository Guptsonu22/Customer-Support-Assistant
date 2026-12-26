import { CheckCircle2, Database, FileText, X } from 'lucide-react';
import { useEffect, useState } from 'react';
import ChatInput from '../components/ChatInput';
import ChatWindow from '../components/ChatWindow';
import Header from '../components/Header';
import Sidebar from '../components/Sidebar';
import { useChat } from '../hooks/useChat';

function InspectorModal({ isOpen, onClose, documentsInfo, evaluationReport }) {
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

  if (!isOpen) return null;

  const docs = documentsInfo?.documents || [];
  const retrieval = evaluationReport?.retrieval_evaluation;
  const ops = evaluationReport?.operational_metrics;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-xs"
      role="dialog"
      aria-modal="true"
      aria-label="Knowledge Base and Evaluation Diagnostics"
      onClick={(event) => {
        if (event.target === event.currentTarget) {
          onClose();
        }
      }}
    >
      <div className="max-h-[85vh] w-full max-w-3xl overflow-y-auto rounded-2xl border border-slate-200 bg-white p-6 shadow-xl">
        <div className="flex items-center justify-between border-b border-slate-200 pb-4">
          <div>
            <h2 className="font-display text-lg font-bold text-slate-900">
              Knowledge Base &amp; RAG Evaluation Diagnostics
            </h2>
            <p className="text-xs text-slate-500">
              Live inventory from ChromaDB and reproducible retrieval evaluation metrics
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close diagnostics"
            className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-lg text-slate-400 transition hover:bg-slate-100 hover:text-slate-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-600"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Indexed PDFs */}
        <div className="mt-5">
          <h3 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
            <Database className="h-3.5 w-3.5 text-teal-600" />
            Indexed Knowledge Base ({documentsInfo?.total_documents || 0} PDFs ·{' '}
            {documentsInfo?.total_chunks || 0} Chunks)
          </h3>
          <div className="mt-3 grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            {docs.map((doc) => (
              <div
                key={doc.source_filename}
                className="rounded-xl border border-slate-200 bg-slate-50/70 p-3 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 font-semibold text-slate-900">
                    <FileText className="h-3.5 w-3.5 text-teal-600" />
                    {doc.document_category}
                  </span>
                  <span className="inline-flex items-center gap-1 font-mono text-[10px] text-emerald-700">
                    <CheckCircle2 className="h-3 w-3" />
                    {doc.chunk_count} chunks
                  </span>
                </div>
                <p className="mt-1 font-mono text-[11px] text-slate-600">
                  {doc.source_filename} · {doc.document_code || 'N/A'}
                </p>
                <p className="mt-0.5 text-[11px] text-slate-500">
                  {doc.page_count} pages · Effective {doc.effective_date || 'N/A'}
                </p>
              </div>
            ))}
          </div>
        </div>

        {/* Measured Retrieval Metrics */}
        <div className="mt-6">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Retrieval &amp; Operational Metrics
          </h3>
          {retrieval ? (
            <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="rounded-xl border border-slate-200 bg-white p-3">
                <p className="text-[11px] text-slate-500">Precision@{retrieval.top_k}</p>
                <p className="mt-1 font-mono text-lg font-bold text-slate-900">
                  {(retrieval.precision_at_k * 100).toFixed(1)}%
                </p>
              </div>
              <div className="rounded-xl border border-slate-200 bg-white p-3">
                <p className="text-[11px] text-slate-500">Recall@{retrieval.top_k}</p>
                <p className="mt-1 font-mono text-lg font-bold text-slate-900">
                  {(retrieval.recall_at_k * 100).toFixed(1)}%
                </p>
              </div>
              <div className="rounded-xl border border-slate-200 bg-white p-3">
                <p className="text-[11px] text-slate-500">MRR</p>
                <p className="mt-1 font-mono text-lg font-bold text-teal-700">
                  {retrieval.mrr.toFixed(3)}
                </p>
              </div>
              <div className="rounded-xl border border-slate-200 bg-white p-3">
                <p className="text-[11px] text-slate-500">Avg Retrieval</p>
                <p className="mt-1 font-mono text-lg font-bold text-slate-900">
                  {ops?.avg_retrieval_latency_ms} ms
                </p>
              </div>
            </div>
          ) : (
            <p className="mt-2 rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs text-slate-600">
              No evaluation report generated yet. Run{' '}
              <code className="font-mono text-slate-900">python -m app.evaluation.evaluate</code>{' '}
              to compute live retrieval metrics.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}

export default function Home() {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(false);

  const {
    sessions,
    activeSession,
    selectedCategory,
    setSelectedCategory,
    isLoading,
    error,
    setError,
    health,
    documentsInfo,
    evaluationReport,
    sendMessage,
    retryLastMessage,
    startNewConversation,
    selectConversation,
    clearCurrentChat,
  } = useChat();

  return (
    <div className="flex h-screen w-full overflow-hidden bg-slate-50 text-slate-900">
      <Sidebar
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        sessions={sessions}
        activeSessionId={activeSession.id}
        selectedCategory={selectedCategory}
        onSelectCategory={setSelectedCategory}
        onNewConversation={startNewConversation}
        onSelectConversation={selectConversation}
        onClearChat={clearCurrentChat}
        health={health}
        documentsInfo={documentsInfo}
      />

      <main className="flex min-w-0 flex-1 flex-col">
        <Header
          health={health}
          selectedCategory={selectedCategory}
          onOpenSidebar={() => setSidebarOpen(true)}
          onOpenInspector={() => setInspectorOpen(true)}
        />

        <ChatWindow
          messages={activeSession.messages}
          isLoading={isLoading}
          error={error}
          onDismissError={() => setError(null)}
          onRetry={retryLastMessage}
          onSelectSuggested={sendMessage}
        />

        <ChatInput
          onSend={sendMessage}
          isLoading={isLoading}
          selectedCategory={selectedCategory}
        />
      </main>

      <InspectorModal
        isOpen={inspectorOpen}
        onClose={() => setInspectorOpen(false)}
        documentsInfo={documentsInfo}
        evaluationReport={evaluationReport}
      />
    </div>
  );
}
