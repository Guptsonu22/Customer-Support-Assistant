import { BarChart3, Menu, ShieldCheck, Wifi, WifiOff } from 'lucide-react';

export default function Header({
  health,
  selectedCategory,
  onOpenSidebar,
  onOpenInspector,
}) {
  const isOnline = health?.status === 'ok';
  const llmReady = Boolean(health?.llm_configured);

  return (
    <header className="sticky top-0 z-20 flex items-center justify-between border-b border-slate-200/90 bg-white/95 px-4 py-3 backdrop-blur sm:px-6">
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onOpenSidebar}
          aria-label="Open navigation menu"
          className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-slate-200 text-slate-600 transition hover:bg-slate-50 lg:hidden"
        >
          <Menu className="h-5 w-5" />
        </button>

        <div>
          <div className="flex items-center gap-2">
            <h1 className="font-display text-base font-bold tracking-tight text-slate-900 sm:text-lg">
              FinBase AI Assistant
            </h1>
            <span className="hidden rounded-full bg-teal-50 px-2.5 py-0.5 text-[11px] font-semibold text-teal-800 ring-1 ring-teal-600/20 sm:inline-flex items-center gap-1">
              <ShieldCheck className="h-3 w-3 text-teal-600" />
              RAG Grounded
            </span>
          </div>
          <p className="text-xs text-slate-500">
            Scope:{' '}
            <span className="font-medium text-slate-700">
              {selectedCategory === 'All Products' ? 'All 6 FinBase Policy Documents' : selectedCategory}
            </span>
          </p>
        </div>
      </div>

      <div className="flex items-center gap-2 sm:gap-3">
        <button
          type="button"
          onClick={onOpenInspector}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:border-teal-300 hover:bg-teal-50/60 hover:text-teal-900"
        >
          <BarChart3 className="h-3.5 w-3.5 text-teal-600" />
          <span className="hidden sm:inline">KB &amp; Eval</span>
        </button>

        <div
          className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium ring-1 ${
            isOnline
              ? llmReady
                ? 'bg-emerald-50 text-emerald-800 ring-emerald-600/20'
                : 'bg-amber-50 text-amber-800 ring-amber-600/20'
              : 'bg-rose-50 text-rose-700 ring-rose-600/20'
          }`}
          title={
            isOnline
              ? llmReady
                ? `Vector store ready (${health?.indexed_chunks || 0} chunks) & ${health?.llm_model} active`
                : 'Vector store ready — configure GEMINI_API_KEY in backend/.env for live LLM answers'
              : 'Backend disconnected'
          }
        >
          {isOnline ? (
            <>
              <span
                className={`h-2 w-2 rounded-full ${
                  llmReady ? 'bg-emerald-500' : 'bg-amber-500'
                }`}
              />
              <Wifi className="h-3.5 w-3.5 hidden sm:block" />
              <span>{llmReady ? 'Live RAG Ready' : 'API Key Pending'}</span>
            </>
          ) : (
            <>
              <WifiOff className="h-3.5 w-3.5" />
              <span>Offline</span>
            </>
          )}
        </div>
      </div>
    </header>
  );
}
