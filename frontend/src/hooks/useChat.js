import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  extractErrorMessage,
  fetchDocuments,
  fetchEvaluationReport,
  fetchHealth,
  resetConversation,
  sendChatMessage,
} from '../services/api';

const STORAGE_KEY = 'finbase_ai_sessions_v1';

function createSession(title = 'New Conversation') {
  const randomId =
    typeof crypto !== 'undefined' && crypto.randomUUID
      ? crypto.randomUUID().slice(0, 10)
      : Math.random().toString(36).slice(2, 12);
  return {
    id: `session_${randomId}`,
    title,
    updatedAt: new Date().toISOString(),
    messages: [],
  };
}

function loadStoredSessions() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [createSession()];
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed) && parsed.length > 0) {
      return parsed;
    }
  } catch {
    // Ignore storage corruption and initialize fresh session
  }
  return [createSession()];
}

export function useChat() {
  const [sessions, setSessions] = useState(loadStoredSessions);
  const [activeSessionId, setActiveSessionId] = useState(() => loadStoredSessions()[0].id);
  const [selectedCategory, setSelectedCategory] = useState('All Products');
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  const [lastFailedQuestion, setLastFailedQuestion] = useState(null);
  const [health, setHealth] = useState(null);
  const [documentsInfo, setDocumentsInfo] = useState(null);
  const [evaluationReport, setEvaluationReport] = useState(null);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions.slice(0, 15)));
    } catch {
      // Ignore quota errors
    }
  }, [sessions]);

  const refreshSystemStatus = useCallback(async () => {
    try {
      const [healthRes, docsRes] = await Promise.all([fetchHealth(), fetchDocuments()]);
      setHealth(healthRes);
      setDocumentsInfo(docsRes);
    } catch {
      setHealth({ status: 'offline', vector_store_ready: false, llm_configured: false });
    }
    try {
      const evalRes = await fetchEvaluationReport();
      setEvaluationReport(evalRes);
    } catch {
      // Optional report before first run
    }
  }, []);

  useEffect(() => {
    refreshSystemStatus();
  }, [refreshSystemStatus]);

  const activeSession = useMemo(() => {
    return sessions.find((s) => s.id === activeSessionId) || sessions[0];
  }, [sessions, activeSessionId]);

  const sendMessage = useCallback(
    async (rawQuestion) => {
      const question = (rawQuestion || '').trim();
      if (!question || isLoading) return;

      const currentId = activeSession.id;
      const userEntry = {
        id: `msg_${Date.now()}_u`,
        role: 'user',
        content: question,
        timestamp: new Date().toISOString(),
      };

      setError(null);
      setLastFailedQuestion(null);
      setIsLoading(true);

      setSessions((prev) =>
        prev.map((sess) => {
          if (sess.id !== currentId) return sess;
          const nextTitle =
            sess.messages.length === 0
              ? question.length > 42
                ? `${question.slice(0, 42)}...`
                : question
              : sess.title;
          return {
            ...sess,
            title: nextTitle,
            updatedAt: new Date().toISOString(),
            messages: [...sess.messages, userEntry],
          };
        })
      );

      try {
        const data = await sendChatMessage({
          question,
          conversationId: currentId,
          categoryFilter: selectedCategory,
        });

        const assistantEntry = {
          id: `msg_${Date.now()}_a`,
          role: 'assistant',
          content: data.answer,
          sources: data.sources || [],
          grounded: Boolean(data.grounded),
          confidence: data.confidence || (data.grounded ? 'high' : 'insufficient'),
          diagnostics: data.diagnostics || null,
          timestamp: new Date().toISOString(),
        };

        setSessions((prev) =>
          prev.map((sess) =>
            sess.id === currentId
              ? {
                  ...sess,
                  updatedAt: new Date().toISOString(),
                  messages: [...sess.messages, assistantEntry],
                }
              : sess
          )
        );
      } catch (err) {
        const friendly = extractErrorMessage(err);
        setError(friendly);
        setLastFailedQuestion(question);
      } finally {
        setIsLoading(false);
      }
    },
    [activeSession, isLoading, selectedCategory]
  );

  const retryLastMessage = useCallback(() => {
    if (!lastFailedQuestion || isLoading) return;
    const question = lastFailedQuestion;
    // Remove the trailing failed user message before retrying cleanly
    setSessions((prev) =>
      prev.map((sess) => {
        if (sess.id !== activeSession.id) return sess;
        const msgs = [...sess.messages];
        if (msgs.length > 0 && msgs[msgs.length - 1].role === 'user') {
          msgs.pop();
        }
        return { ...sess, messages: msgs };
      })
    );
    sendMessage(question);
  }, [activeSession, isLoading, lastFailedQuestion, sendMessage]);

  const startNewConversation = useCallback(() => {
    const fresh = createSession();
    setSessions((prev) => [fresh, ...prev].slice(0, 15));
    setActiveSessionId(fresh.id);
    setError(null);
    setLastFailedQuestion(null);
  }, []);

  const selectConversation = useCallback((sessionId) => {
    setActiveSessionId(sessionId);
    setError(null);
    setLastFailedQuestion(null);
  }, []);

  const clearCurrentChat = useCallback(async () => {
    const currentId = activeSession.id;
    try {
      await resetConversation(currentId);
    } catch {
      // Clear locally even if backend was offline
    }
    setSessions((prev) =>
      prev.map((sess) =>
        sess.id === currentId
          ? { ...sess, title: 'New Conversation', updatedAt: new Date().toISOString(), messages: [] }
          : sess
      )
    );
    setError(null);
    setLastFailedQuestion(null);
  }, [activeSession]);

  return {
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
    refreshSystemStatus,
    sendMessage,
    retryLastMessage,
    startNewConversation,
    selectConversation,
    clearCurrentChat,
  };
}
