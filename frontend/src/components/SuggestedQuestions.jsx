import { ArrowUpRight } from 'lucide-react';

const SUGGESTED_QUESTIONS = [
  {
    category: 'Fixed Deposits & Wealth',
    question: 'What is the minimum FD deposit amount?',
  },
  {
    category: 'UPI & Payments',
    question: 'What happens when a UPI payment fails?',
  },
  {
    category: 'Credit Cards',
    question: 'What are the credit card cashback benefits?',
  },
  {
    category: 'Savings Accounts',
    question: 'What is the savings account interest rate?',
  },
  {
    category: 'Personal Loans',
    question: 'What are personal loan foreclosure charges?',
  },
  {
    category: 'KYC & Security',
    question: 'Which documents are accepted for KYC?',
  },
];

export default function SuggestedQuestions({ onSelectQuestion, disabled }) {
  return (
    <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
      {SUGGESTED_QUESTIONS.map((item) => (
        <button
          key={item.question}
          type="button"
          disabled={disabled}
          onClick={() => onSelectQuestion(item.question)}
          className="group flex items-start justify-between gap-3 rounded-xl border border-slate-200 bg-white p-3.5 text-left shadow-2xs transition hover:border-teal-400 hover:bg-teal-50/30 hover:shadow-sm disabled:cursor-not-allowed disabled:opacity-60"
        >
          <div>
            <span className="inline-block text-[10px] font-semibold uppercase tracking-wider text-teal-700">
              {item.category}
            </span>
            <p className="mt-1 text-sm font-medium text-slate-800 group-hover:text-slate-950">
              {item.question}
            </p>
          </div>
          <ArrowUpRight className="mt-0.5 h-4 w-4 shrink-0 text-slate-300 transition group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-teal-600" />
        </button>
      ))}
    </div>
  );
}
