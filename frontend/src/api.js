/**
 * api.js — Axios API client for Code Mentor Agent frontend.
 *
 * Base URL is read from the VITE_API_BASE_URL environment variable
 * (set in .env or .env.local).  Falls back to localhost:8000 for development.
 *
 * All functions return the parsed response data directly (not the Axios
 * response wrapper) so callers work with plain objects.
 * On error they throw an Error with a human-readable message.
 */

import axios from 'axios';

// ---------------------------------------------------------------------------
// Axios instance
// ---------------------------------------------------------------------------

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000',
  timeout: 90_000,   // 90 s — code execution + LLM calls can be slow
  headers: { 'Content-Type': 'application/json' },
});

// ── Request interceptor (dev logging) ────────────────────────────────────────
api.interceptors.request.use(
  (config) => {
    if (import.meta.env.DEV) {
      console.debug(
        `[API] ${config.method?.toUpperCase()} ${config.baseURL}${config.url}`,
      );
    }
    return config;
  },
  (error) => Promise.reject(error),
);

// ── Response interceptor (normalise errors) ───────────────────────────────────
api.interceptors.response.use(
  (response) => response.data,      // unwrap to plain data object
  (error) => {
    const serverDetail =
      error.response?.data?.detail ??
      error.response?.data?.error ??
      null;

    const message =
      serverDetail ??
      (error.code === 'ECONNABORTED'
        ? 'Request timed out. The code execution service may be slow — please try again.'
        : error.message ?? 'An unknown network error occurred.');

    return Promise.reject(new Error(message));
  },
);

// ---------------------------------------------------------------------------
// API functions
// ---------------------------------------------------------------------------

/**
 * Submit code for execution and AI evaluation.
 *
 * @param {string} code            - Source code to run.
 * @param {string} language        - Language name (python, javascript, java, c++).
 * @param {string} [expectedOutput] - Optional expected stdout string.
 * @param {string} [sessionId]     - Session UUID (omit to let backend auto-generate).
 * @returns {Promise<object>}      - CodeSubmitResponse from the backend.
 */
export const submitCode = (code, language, expectedOutput = '', sessionId = null) =>
  api.post('/submit', {
    code,
    language,
    expected_output: expectedOutput,
    ...(sessionId ? { session_id: sessionId } : {}),
  });

/**
 * Retrieve stored hints for a past session.
 *
 * @param {string} sessionId - Session UUID.
 * @returns {Promise<object>} - HintsResponse from the backend.
 */
export const getHints = (sessionId) => api.get(`/hints/${sessionId}`);

/**
 * Retrieve full submission history for a session.
 *
 * @param {string} sessionId - Session UUID.
 * @returns {Promise<object>} - HistoryResponse from the backend.
 */
export const getHistory = (sessionId) => api.get(`/history/${sessionId}`);

/**
 * Retrieve top recurring error patterns for a session.
 *
 * @param {string} sessionId - Session UUID.
 * @returns {Promise<object>} - WeaknessResponse from the backend.
 */
export const getWeaknesses = (sessionId) => api.get(`/weaknesses/${sessionId}`);

/**
 * Health-check the backend.
 *
 * @returns {Promise<object>} - { status, version, uptime_seconds }
 */
export const healthCheck = () => api.get('/health');

export default api;
