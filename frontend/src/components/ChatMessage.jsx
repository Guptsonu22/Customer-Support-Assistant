import { AlertTriangle, CheckCircle2, Clock } from 'lucide-react';
import SourceReferences from './SourceReferences';

function formatMessageLines(text) {
  return (text || '').split('\n').filter((line, idx, arr) => {
    // Collapse double blank lines cleanly
    return !(line.trim() === '' && idx > 0 && arr[idx - 1].trim() === '');
  });
}

function renderInlineFormatting(text) {
  const parts = String(text || '').split(/(\*\*[^*]+\*\*)/g);
  return parts.map((part, idx) => {
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return (
        <strong key={idx} className="font-semibold text-slate-950">
          {part.slice(2, -2)}
        </strong>
      );
    }
    return part;
  });
}

export default function ChatMessage({ message }) {
  const isUser = message.role === 'user';

  if (isUser) {
    return (
      <div className="flex justify-end">
        <div className="min-w-0 max-w-[85%] rounded-2xl rounded-br-sm bg-slate-900 px-4 py-3 text-sm leading-relaxed text-white shadow-sm sm:max-w-[75%]">
          <p className="whitespace-pre-wrap break-words [overflow-wrap:anywhere]">{message.content}</p>
        </div>
      </div>
    );
  }

  const grounded = Boolean(message.grounded);
  const lines = formatMessageLines(message.content);

  return (
    <div className="flex items-start gap-3">
      <div
        className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-xs font-bold text-white shadow-xs ${
          grounded ? 'bg-teal-600' : 'bg-amber-600'
        }`}
      >
        FB
      </div>

      <article
        className={`min-w-0 flex-1 rounded-2xl rounded-tl-sm border p-4 shadow-2xs sm:max-w-[86%] ${
          grounded
            ? 'border-slate-200 bg-white'
            : 'border-amber-200 bg-amber-50/60'
        }`}
      >
        {/* Grounding & Telemetry Badge Row */}
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
          {grounded ? (
            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-800 ring-1 ring-emerald-600/20">
              <CheckCircle2 className="h-3 w-3 text-emerald-600" />
              Grounded in FinBase Policy
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2.5 py-0.5 text-[11px] font-semibold text-amber-900 ring-1 ring-amber-600/20">
              <AlertTriangle className="h-3 w-3 text-amber-700" />
              Information Not Found in Knowledge Base
            </span>
          )}

          {message.diagnostics && (
            <span className="inline-flex items-center gap-1 font-mono text-[10px] text-slate-400">
              <Clock className="h-3 w-3" />
              {Math.round(message.diagnostics.total_latency_ms)} ms
            </span>
          )}
        </div>

        {/* Formatted Answer Body */}
        <div className="space-y-1.5 text-sm leading-relaxed text-slate-800">
          {lines.map((line, index) => {
            const trimmed = line.trim();
            if (!trimmed) return <div key={index} className="h-1" />;
            if (trimmed.startsWith('- ') || trimmed.startsWith('• ') || trimmed.startsWith('* ')) {
              return (
                <div key={index} className="flex items-start gap-2 pl-1">
                  <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-teal-600" />
                  <span className="min-w-0 break-words [overflow-wrap:anywhere]">{renderInlineFormatting(trimmed.slice(2))}</span>
                </div>
              );
            }
            const numberedMatch = trimmed.match(/^(\d+)\.\s+(.*)$/);
            if (numberedMatch) {
              return (
                <div key={index} className="flex items-start gap-2 pl-1">
                  <span className="min-w-[1.25rem] shrink-0 font-semibold text-teal-700">
                    {numberedMatch[1]}.
                  </span>
                  <span className="min-w-0 break-words [overflow-wrap:anywhere]">{renderInlineFormatting(numberedMatch[2])}</span>
                </div>
              );
            }
            return (
              <p key={index} className="whitespace-pre-wrap break-words [overflow-wrap:anywhere]">
                {renderInlineFormatting(line)}
              </p>
            );
          })}
        </div>

        {/* Expandable Source Citations */}
        {grounded && <SourceReferences sources={message.sources} />}
      </article>
    </div>
  );
}
