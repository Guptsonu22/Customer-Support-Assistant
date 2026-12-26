import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import App from '../App';
import * as api from '../services/api';

vi.mock('../services/api', async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    fetchHealth: vi.fn(),
    fetchDocuments: vi.fn(),
    fetchEvaluationReport: vi.fn(),
    sendChatMessage: vi.fn(),
    resetConversation: vi.fn(),
  };
});

describe('FinBase AI Customer Support Frontend', () => {
  beforeEach(() => {
    localStorage.clear();
    vi.clearAllMocks();
    api.fetchHealth.mockResolvedValue({
      status: 'ok',
      vector_store_ready: true,
      indexed_documents: 6,
      indexed_chunks: 970,
      llm_configured: true,
      llm_model: 'gemini-3.5-flash-lite',
    });
    api.fetchDocuments.mockResolvedValue({
      total_documents: 6,
      total_chunks: 970,
      documents: [
        {
          source_filename: 'sample_1.pdf',
          document_category: 'Fixed Deposits & Wealth',
          document_code: 'FB-POL-FDW-2026-V3',
          effective_date: 'October 1, 2026',
          page_count: 25,
          chunk_count: 159,
        },
      ],
    });
    api.fetchEvaluationReport.mockRejectedValue(new Error('not generated'));
  });

  it('renders branding, knowledge base status, and all six suggested questions', async () => {
    render(<App />);
    expect(screen.getByText('FinBase AI Assistant')).toBeInTheDocument();
    expect(screen.getByText('What is the minimum FD deposit amount?')).toBeInTheDocument();
    expect(screen.getByText('What happens when a UPI payment fails?')).toBeInTheDocument();
    expect(screen.getByText('What are the credit card cashback benefits?')).toBeInTheDocument();
    expect(screen.getByText('What is the savings account interest rate?')).toBeInTheDocument();
    expect(screen.getByText('What are personal loan foreclosure charges?')).toBeInTheDocument();
    expect(screen.getByText('Which documents are accepted for KYC?')).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText('Live RAG Ready')).toBeInTheDocument();
      expect(screen.getByText('6 / 6 PDFs')).toBeInTheDocument();
    });
  });

  it('submits a suggested question and renders grounded answer with expandable citations', async () => {
    api.sendChatMessage.mockResolvedValue({
      answer:
        'The applicable foreclosure charge before 24 months is **3%** of the outstanding principal plus 18% GST.',
      grounded: true,
      confidence: 'high',
      conversation_id: 'session_test',
      diagnostics: { total_latency_ms: 145 },
      sources: [
        {
          document: 'sample_5.pdf',
          document_category: 'Personal Loans',
          document_code: 'FB-POL-PL-2026-V4',
          effective_date: 'October 1, 2026',
          section: 'Section 6.2: Foreclosure Charges & Rules',
          page: 3,
          policy_reference: 'Section 6.2',
          excerpt: 'The applicable foreclosure charge is 3% of the outstanding principal...',
          relevance_score: 0.84,
          chunk_id: 'sample_5.pdf::p03::c0010',
        },
      ],
    });

    render(<App />);
    fireEvent.click(screen.getByText('What are personal loan foreclosure charges?'));

    await waitFor(() => {
      expect(screen.getByText('3%')).toBeInTheDocument();
      expect(screen.getByText(/Verified Policy Sources/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByText(/Verified Policy Sources/i));
    expect(screen.getByText('Section 6.2: Foreclosure Charges & Rules')).toBeInTheDocument();
  });

  it('renders numbered steps and inline bold formatting without raw markdown tokens', async () => {
    api.sendChatMessage.mockResolvedValue({
      answer: '1. Toggle **Freeze All Cards**\n2. Call 1800-FIN-BASE immediately.',
      grounded: true,
      confidence: 'high',
      conversation_id: 'session_fmt',
      sources: [],
    });

    render(<App />);
    const input = screen.getByLabelText('Ask a FinBase support question');
    expect(input).toHaveAttribute('placeholder', 'Ask a FinBase question...');
    fireEvent.change(input, { target: { value: 'My card is stolen' } });
    fireEvent.submit(input.closest('form'));

    await waitFor(() => {
      expect(screen.getByText('1.')).toBeInTheDocument();
      expect(screen.getByText('Freeze All Cards')).toBeInTheDocument();
      expect(screen.queryByText(/\*\*Freeze All Cards\*\*/)).not.toBeInTheDocument();
    });
  });

  it('renders unsupported-information state when grounded is false', async () => {
    api.sendChatMessage.mockResolvedValue({
      answer: "I couldn't find information about this service in the supplied FinBase knowledge base.",
      grounded: false,
      confidence: 'insufficient',
      conversation_id: 'session_test',
      sources: [],
    });

    render(<App />);
    const input = screen.getByLabelText('Ask a FinBase support question');
    fireEvent.change(input, { target: { value: 'Does FinBase offer a 30-year home loan?' } });
    fireEvent.submit(input.closest('form'));

    await waitFor(() => {
      expect(screen.getByText('Information Not Found in Knowledge Base')).toBeInTheDocument();
      expect(screen.queryByText(/Verified Policy Sources/i)).not.toBeInTheDocument();
    });
  });

  it('displays API error state gracefully when backend fails', async () => {
    api.sendChatMessage.mockRejectedValue(new Error('GEMINI_API_KEY is missing'));

    render(<App />);
    const input = screen.getByLabelText('Ask a FinBase support question');
    fireEvent.change(input, { target: { value: 'What is the FD rate?' } });
    fireEvent.submit(input.closest('form'));

    await waitFor(() => {
      expect(screen.getByRole('alert')).toBeInTheDocument();
      expect(screen.getByText(/GEMINI_API_KEY is missing/i)).toBeInTheDocument();
    });
  });

  it('prevents whitespace submission, wraps long unbroken tokens, and closes KB modal via Escape and backdrop', async () => {
    api.sendChatMessage.mockResolvedValue({
      answer: 'Safe grounded reply.',
      grounded: true,
      confidence: 'high',
      conversation_id: 'session_wrap',
      sources: [],
    });

    render(<App />);
    const input = screen.getByLabelText('Ask a FinBase support question');
    const sendBtn = screen.getByLabelText('Send message');
    fireEvent.change(input, { target: { value: '   ' } });
    expect(sendBtn).toBeDisabled();

    // Long unbroken URL wraps inside bubble instead of overflowing viewport
    const longToken = `https://example.com/${'a'.repeat(120)}`;
    fireEvent.change(input, { target: { value: longToken } });
    expect(sendBtn).not.toBeDisabled();
    fireEvent.submit(input.closest('form'));

    await waitFor(() => {
      const bubbleText = screen.getByText(longToken);
      expect(bubbleText.className).toContain('[overflow-wrap:anywhere]');
    });

    // Modal accessible name on narrow/desktop + closes on Escape and backdrop click
    const kbBtn = screen.getByLabelText('Open Knowledge Base and Evaluation Diagnostics');
    fireEvent.click(kbBtn);
    const dialog = screen.getByRole('dialog');
    expect(dialog).toBeInTheDocument();

    fireEvent.keyDown(window, { key: 'Escape' });
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();

    fireEvent.click(kbBtn);
    const reopened = screen.getByRole('dialog');
    fireEvent.click(reopened);
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });
});
