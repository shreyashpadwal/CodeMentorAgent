/**
 * App.jsx — Root layout for Code Mentor Agent frontend.
 *
 * Layout:
 *   Header  — logo, session ID chip, backend status dot
 *   Main    — two columns: CodeEditor (left 55%) | right panel (45%)
 *   Right   — stacked: OutputPanel + HintPanel (scrollable column)
 */

import { useState, useCallback } from 'react';
import CodeEditor  from './components/CodeEditor.jsx';
import OutputPanel from './components/OutputPanel.jsx';
import HintPanel   from './components/HintPanel.jsx';
import { submitCode } from './api.js';
import styles from './App.module.css';

// ── Stable session ID for this browser tab ───────────────────────────────────
function generateSessionId() {
  if (typeof crypto !== 'undefined' && crypto.randomUUID) {
    return crypto.randomUUID();
  }
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
}

const SESSION_ID = generateSessionId();

// ---------------------------------------------------------------------------
// App
// ---------------------------------------------------------------------------

export default function App() {
  const [result,    setResult]    = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [apiError,  setApiError]  = useState(null);

  const handleSubmit = useCallback(async (code, language, expectedOutput) => {
    setIsLoading(true);
    setApiError(null);
    setResult(null);

    try {
      const data = await submitCode(code, language, expectedOutput, SESSION_ID);
      setResult(data);
    } catch (err) {
      setApiError(err.message ?? 'Submission failed. Is the backend running?');
    } finally {
      setIsLoading(false);
    }
  }, []);

  const hints = result?.hints ?? [];

  return (
    <div className={styles.app}>
      {/* ── Header ─────────────────────────────────────────────── */}
      <header className={styles.header}>
        <div className={styles.logo}>
          <span className={styles.logoIcon} aria-hidden="true">🧠</span>
          <span className={styles.logoText}>Code Mentor</span>
          <span className={styles.logoBadge}>Agent</span>
        </div>

        <div className={styles.headerMeta}>
          {isLoading && (
            <div className={styles.analysing}>
              <span className={styles.miniSpinner} />
              Analysing…
            </div>
          )}

          <div className={styles.sessionChip} title="Session ID (stays constant for this tab)">
            <span className={styles.sessionDot} />
            <span className={styles.sessionLabel}>Session</span>
            <span className={styles.sessionId}>{SESSION_ID.slice(0, 8)}…</span>
          </div>
        </div>
      </header>

      {/* ── Main content ────────────────────────────────────────── */}
      <main className={styles.main}>
        {/* Left: Editor */}
        <section className={styles.editorCol} aria-label="Code editor">
          <CodeEditor onSubmit={handleSubmit} isLoading={isLoading} />
        </section>

        {/* Right: Output + Hints */}
        <section className={styles.outputCol} aria-label="Output and hints">
          <OutputPanel
            result={result}
            isLoading={isLoading}
            error={apiError}
          />

          {hints.length > 0 && (
            <HintPanel hints={hints} />
          )}
        </section>
      </main>

      {/* ── Full-screen loading overlay (only on very slow responses) ── */}
      {isLoading && (
        <div className={styles.loadingOverlay} aria-live="polite" aria-busy="true">
          <div className={styles.overlayCard}>
            <div className={styles.overlaySpinner} />
            <p className={styles.overlayTitle}>Running your code…</p>
            <p className={styles.overlayDesc}>
              Executing → Evaluating → Diagnosing (if needed)
            </p>
            <div className={styles.overlaySteps}>
              {['Execute', 'Evaluate', 'Diagnose', 'Patch'].map((s, i) => (
                <span key={s} className={styles.overlayStep} style={{ animationDelay: `${i * 0.18}s` }}>
                  {s}
                </span>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
