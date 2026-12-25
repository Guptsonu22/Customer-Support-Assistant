import { ChevronDown, ChevronUp, FileText } from 'lucide-react';
import { useState } from 'react';

export default function SourceReferences({ sources = [] }) {
  const [expanded, setExpanded] = useState(false);

  if (!sources || sources.length === 0) return null;

  return (
    <div className="mt-3 border-t border-slate-100 pt-3">
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        className="flex w-full items-center justify-between rounded-lg bg-slate-50 px-3 py-2 text-left text-xs font-semibold text-slate-700 transition hover:bg-slate-100"
        aria-expanded={expanded}
      >
        <span className="flex items-center gap-2">
          <FileText className="h-3.5 w-3.5 text-teal-600" />
          <span>
            Verified Policy Sources ({sources.length}{' '}
            {sources.length === 1 ? 'citation' : 'citations'})
          </span>
        </span>
        {expanded ? (
          <ChevronUp className="h-4 w-4 text-slate-400" />
        ) : (
          <ChevronDown className="h-4 w-4 text-slate-400" />
        )}
      </button>

      {/* Compact preview pills when collapsed */}
      {!expanded && (
        <div className="mt-2 flex flex-wrap gap-1.5">
          {sources.map((src) => (
            <button
              key={src.chunk_id}
              type="button"
              onClick={() => setExpanded(true)}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-600 transition hover:border-teal-300 hover:text-teal-800"
            >
              <span className="font-mono text-teal-700">{src.document}</span>
              <span className="text-slate-300">·</span>
              <span>p.{src.page}</span>
              {src.policy_reference && (
                <>
                  <span className="text-slate-300">·</span>
                  <span className="truncate max-w-[140px]">{src.policy_reference}</span>
                </>
              )}
            </button>
          ))}
        </div>
      )}

      {/* Expanded full source cards */}
      {expanded && (
        <div className="mt-2.5 space-y-2">
          {sources.map((src, idx) => (
            <div
              key={src.chunk_id || `${src.document}-${idx}`}
              className="rounded-xl border border-slate-200/90 bg-slate-50/70 p-3 text-xs"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="rounded bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-white">
                    {src.document}
                  </span>
                  <span className="font-semibold text-slate-800">
                    {src.document_category}
                  </span>
                  <span className="text-slate-400">·</span>
                  <span className="font-medium text-slate-600">Page {src.page}</span>
                </div>

                <span className="rounded-full bg-teal-50 px-2 py-0.5 font-mono text-[10px] font-semibold text-teal-800 ring-1 ring-teal-600/20">
                  Match {(src.relevance_score * 100).toFixed(0)}%
                </span>
              </div>

              <p className="mt-1.5 font-semibold text-slate-900">{src.section}</p>

              <div className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 text-[11px] text-slate-500">
                {src.policy_reference && (
                  <span>
                    Ref: <span className="font-mono text-slate-700">{src.policy_reference}</span>
                  </span>
                )}
                {src.document_code && (
                  <span>
                    Doc: <span className="font-mono text-slate-700">{src.document_code}</span>
                  </span>
                )}
                {src.effective_date && <span>Effective: {src.effective_date}</span>}
              </div>

              {src.excerpt && (
                <blockquote className="mt-2 rounded-lg border-l-2 border-teal-500 bg-white px-3 py-2 text-[11px] leading-relaxed text-slate-600">
                  “{src.excerpt}”
                </blockquote>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
