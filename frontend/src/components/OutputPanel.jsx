/**
 * OutputPanel.jsx — Displays execution results from the backend.
 *
 * Props:
 *   result   — CodeSubmitResponse object or null
 *   isLoading — bool (show skeleton while awaiting response)
 *   error    — string | null (API-level error message)
 */

import { useState, useCallback } from 'react';
import styles from './OutputPanel.module.css';

// ---------------------------------------------------------------------------
// Sub-components
// ---------------------------------------------------------------------------

function ResultBadge({ result }) {
  const map = {
    pass:         { label: 'Passed',              icon: '✅', cls: styles.badgePass    },
    fail:         { label: 'Failed',              icon: '❌', cls: styles.badgeFail    },
    max_attempts: { label: 'Max Attempts Reached', icon: '⚠️', cls: styles.badgeWarn   },
  };
  const cfg = map[result] ?? { label: result, icon: '🔄', cls: styles.badgeNeutral };

  return (
    <span className={`${styles.badge} ${cfg.cls}`}>
      <span className={styles.badgeIcon} aria-hidden="true">{cfg.icon}</span>
      {cfg.label}
    </span>
  );
}

function SectionLabel({ children }) {
  return <p className={styles.sectionLabel}>{children}</p>;
}

function CopyButton({ text }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = useCallback(async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      /* ignore */
    }
  }, [text]);

  return (
    <button className={styles.copyBtn} onClick={handleCopy} title="Copy to clipboard">
      {copied ? '✓ Copied' : 'Copy'}
    </button>
  );
}

function CodeBlock({ code, language = 'plaintext' }) {
  return (
    <div className={styles.codeBlock}>
      <div className={styles.codeHeader}>
        <span className={styles.codeLang}>{language}</span>
        <CopyButton text={code} />
      </div>
      <pre className={styles.codePre}><code>{code}</code></pre>
    </div>
  );
}

function DiagnosisCard({ diagnosis }) {
  if (!diagnosis || Object.keys(diagnosis).length === 0) return null;

  const rows = [
    { key: 'error_type',             label: 'Error Type'  },
    { key: 'line_number',            label: 'Line'        },
    { key: 'root_cause',             label: 'Root Cause'  },
    { key: 'suggested_fix_approach', label: 'Fix Strategy'},
    { key: 'severity',               label: 'Severity'    },
  ];

  const severityClass = {
    critical: styles.sevCritical,
    high:     styles.sevHigh,
    medium:   styles.sevMedium,
    low:      styles.sevLow,
  };

  return (
    <div className={styles.diagCard}>
      <p className={styles.diagTitle}>🔍 Error Diagnosis</p>
      <div className={styles.diagGrid}>
        {rows.map(({ key, label }) => {
          const val = diagnosis[key];
          if (val === null || val === undefined || val === '') return null;
          return (
            <div key={key} className={styles.diagRow}>
              <span className={styles.diagKey}>{label}</span>
              <span
                className={`${styles.diagVal} ${
                  key === 'severity' ? (severityClass[val] ?? '') : ''
                }`}
              >
                {String(val)}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Skeleton loader
// ---------------------------------------------------------------------------

function OutputSkeleton() {
  return (
    <div className={styles.skeleton}>
      <div className={`${styles.skRow} ${styles.skBadge}`} />
      <div className={`${styles.skRow} ${styles.skMeta}`} />
      <div className={`${styles.skRow} ${styles.skBlock}`} />
      <div className={`${styles.skRow} ${styles.skBlock}`} />
    </div>
  );
}

// ---------------------------------------------------------------------------
// Empty state
// ---------------------------------------------------------------------------

function EmptyState() {
  return (
    <div className={styles.emptyState}>
      <div className={styles.emptyIcon} aria-hidden="true">⚡</div>
      <p className={styles.emptyTitle}>Ready to run</p>
      <p className={styles.emptyDesc}>
        Write your code on the left, then click{' '}
        <strong>Run Code</strong> to execute and evaluate it.
      </p>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Main component
// ---------------------------------------------------------------------------

export default function OutputPanel({ result, isLoading, error }) {
  if (isLoading) return (
    <div className={styles.panel}>
      <p className={styles.panelTitle}>Output</p>
      <OutputSkeleton />
    </div>
  );

  if (error) return (
    <div className={styles.panel}>
      <p className={styles.panelTitle}>Output</p>
      <div className={styles.errorBanner}>
        <span>⚠️</span>
        <span>{error}</span>
      </div>
    </div>
  );

  if (!result) return (
    <div className={styles.panel}>
      <p className={styles.panelTitle}>Output</p>
      <EmptyState />
    </div>
  );

  const { result: verdict, final_code, stdout, attempts_taken,
          execution_time_ms, diagnosis, language, final_response } = result;

  return (
    <div className={`${styles.panel} ${styles.hasResult}`}>
      {/* Header row */}
      <div className={styles.panelHeader}>
        <p className={styles.panelTitle}>Output</p>
        <ResultBadge result={verdict} />
      </div>

      {/* Meta stats */}
      <div className={styles.metaRow}>
        <span className={styles.metaPill}>
          🔁 {attempts_taken} attempt{attempts_taken !== 1 ? 's' : ''}
        </span>
        <span className={styles.metaPill}>
          ⏱ {(execution_time_ms / 1000).toFixed(2)}s
        </span>
        {language && (
          <span className={styles.metaPill}>
            📁 {language}
          </span>
        )}
      </div>

      {/* Stdout */}
      {stdout && (
        <div className={styles.section}>
          <SectionLabel>Standard Output</SectionLabel>
          <CodeBlock code={stdout} language="stdout" />
        </div>
      )}

      {/* Fixed code (only when patched) */}
      {final_code && verdict !== 'fail' && (
        <div className={styles.section}>
          <SectionLabel>
            {verdict === 'pass' && attempts_taken > 1
              ? `✨ Fixed Code (after ${attempts_taken} attempts)`
              : 'Submitted Code'}
          </SectionLabel>
          <CodeBlock code={final_code} language={language ?? 'code'} />
        </div>
      )}

      {/* Diagnosis */}
      {(verdict === 'fail' || verdict === 'max_attempts') && (
        <div className={styles.section}>
          <DiagnosisCard diagnosis={diagnosis} />
        </div>
      )}

      {/* Final response markdown summary */}
      {final_response && (
        <div className={styles.section}>
          <SectionLabel>Summary</SectionLabel>
          <div className={styles.summary}>{final_response}</div>
        </div>
      )}
    </div>
  );
}
