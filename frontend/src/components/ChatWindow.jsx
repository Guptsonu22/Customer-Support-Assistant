import { Shield } from 'lucide-react';
import { useEffect, useRef } from 'react';
import ChatMessage from './ChatMessage';
import ErrorMessage from './ErrorMessage';
import LoadingIndicator from './LoadingIndicator';
import SuggestedQuestions from './SuggestedQuestions';

export default function ChatWindow({
  messages,
  isLoading,
  error,
  onDismissError,
  onRetry,
  onSelectSuggested,
}) {
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading, error]);

  const isEmpty = !messages || messages.length === 0;

  return (
    <div className="flex-1 overflow-y-auto px-4 py-6 sm:px-6">
      <div className="mx-auto max-w-4xl space-y-5">
        {isEmpty ? (
          <div className="py-4 sm:py-8">
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs sm:p-8">
              <div className="flex items-start gap-4">
                <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-teal-50 text-teal-700 ring-1 ring-teal-600/20">
                  <Shield className="h-6 w-6" />
                </div>
                <div>
                  <h2 className="font-display text-xl font-bold tracking-tight text-slate-900">
                    Welcome to FinBase Customer Support
                  </h2>
                  <p className="mt-1.5 text-sm leading-relaxed text-slate-600">
                    I answer customer questions directly from FinBase’s six verified product manuals — covering Fixed Deposits &amp; Wealth, UPI &amp; Refund Settlement, Credit Cards, Digital Savings Accounts, Personal Loans, and KYC &amp; Security. Every answer includes verifiable policy citations and declines to guess when information is unavailable.
                  </p>
                </div>
              </div>

              <div className="mt-6">
                <p className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Suggested Financial Questions
                </p>
                <SuggestedQuestions onSelectQuestion={onSelectSuggested} disabled={isLoading} />
              </div>
            </div>
          </div>
        ) : (
          <div className="space-y-5">
            {messages.map((msg) => (
              <ChatMessage key={msg.id} message={msg} />
            ))}
          </div>
        )}

        {isLoading && <LoadingIndicator />}
        {error && (
          <ErrorMessage
            message={error}
            onRetry={onRetry}
            onDismiss={onDismissError}
          />
        )}
        <div ref={bottomRef} />
      </div>
    </div>
  );
}
