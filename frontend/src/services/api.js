import axios from 'axios';

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(/\/$/, '');

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 120000,
  headers: {
    'Content-Type': 'application/json',
  },
});

export function extractErrorMessage(error) {
  if (error?.response?.data?.detail) {
    return error.response.data.detail;
  }
  if (error?.code === 'ECONNABORTED') {
    return 'The request timed out while waiting for FinBase AI. Please try again.';
  }
  if (error?.message === 'Network Error') {
    return `Unable to reach the FinBase API at ${API_BASE_URL}. Ensure the FastAPI server is running.`;
  }
  return error?.message || 'An unexpected error occurred while contacting FinBase AI.';
}

export async function fetchHealth() {
  const { data } = await apiClient.get('/health');
  return data;
}

export async function fetchDocuments() {
  const { data } = await apiClient.get('/api/documents');
  return data;
}

export async function sendChatMessage({ question, conversationId, categoryFilter, topK }) {
  const payload = {
    question,
    conversation_id: conversationId || undefined,
    category_filter: categoryFilter && categoryFilter !== 'All Products' ? categoryFilter : undefined,
    top_k: topK || undefined,
  };
  const { data } = await apiClient.post('/api/chat', payload);
  return data;
}

export async function resetConversation(conversationId) {
  const { data } = await apiClient.post('/api/chat/reset', {
    conversation_id: conversationId,
  });
  return data;
}

export async function fetchEvaluationReport() {
  const { data } = await apiClient.get('/api/evaluation');
  return data;
}
