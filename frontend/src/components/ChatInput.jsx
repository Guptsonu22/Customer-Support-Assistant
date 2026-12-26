import { SendHorizonal } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';

export default function ChatInput({ onSend, isLoading, selectedCategory }) {
  const [value, setValue] = useState('');
  const textareaRef = useRef(null);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 144)}px`;
  }, [value]);

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!value.trim() || isLoading) return;
    onSend(value);
    setValue('');
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  };

  return (
    <div className="border-t border-slate-200 bg-white/95 px-4 py-3 backdrop-blur sm:px-6">
      <form onSubmit={handleSubmit} className="mx-auto max-w-4xl">
        <div className="flex items-end gap-2 rounded-2xl border border-slate-300 bg-slate-50/70 p-2 transition focus-within:border-teal-600 focus-within:bg-white focus-within:ring-2 focus-within:ring-teal-600/15">
          <textarea
            ref={textareaRef}
            rows={1}
            value={value}
            onChange={(e) => setValue(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={isLoading}
            aria-label="Ask a FinBase support question"
            placeholder={
              selectedCategory === 'All Products'
                ? 'Ask a FinBase question...'
                : `Ask about ${selectedCategory.split('&')[0].trim()}...`
            }
            className="max-h-36 min-h-[44px] flex-1 resize-none bg-transparent px-2 py-2.5 leading-5 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none disabled:opacity-60"
          />
          <button
            type="submit"
            disabled={!value.trim() || isLoading}
            aria-label="Send message"
            className="inline-flex h-11 min-w-[44px] shrink-0 items-center justify-center gap-1.5 rounded-xl bg-teal-600 px-3.5 text-sm font-semibold text-white shadow-xs transition hover:bg-teal-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-600 focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:bg-slate-300 sm:px-4"
          >
            <span className="hidden sm:inline">Send</span>
            <SendHorizonal className="h-4 w-4" />
          </button>
        </div>
        <p className="mt-2 text-center text-[11px] text-slate-400">
          Answers are strictly grounded in the supplied FinBase knowledge base (effective Oct 1, 2026). Contact FinBase customer support for account-specific assistance.
        </p>
      </form>
    </div>
  );
}
