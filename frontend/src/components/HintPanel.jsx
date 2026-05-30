/**
 * HintPanel.jsx — Progressive hint reveal panel.
 *
 * Props:
 *   hints  — string[] (1–3 hints from the backend)
 *
 * Hint 1 is revealed immediately.
 * Hints 2 and 3 are unlocked by clicking "Show Next Hint".
 */

import { useState, useCallback } from 'react';
import styles from './HintPanel.module.css';

// ---------------------------------------------------------------------------
// Sub-components
// ---------------------------------------------------------------------------

function HintCard({ index, text, isRevealed, isNext, onReveal }) {
  const number   = index + 1;
  const isLocked = !isRevealed;

  return (
    <div
      className={`${styles.hintCard} ${
        isRevealed ? styles.revealed : styles.locked
      } ${isNext && !isRevealed ? styles.nextToReveal : ''}`}
    >
      {/* Number badge */}
      <div className={`${styles.hintNum} ${isRevealed ? styles.hintNumActive : ''}`}>
        {isLocked ? '🔒' : '💡'}
      </div>

      {/* Content */}
      <div className={styles.hintBody}>
        <p className={styles.hintLabel}>
          Hint {number}
          {isRevealed && <span className={styles.revealedTag}>revealed</span>}
        </p>

        {isRevealed ? (
          <p className={styles.hintText}>{text}</p>
        ) : isNext ? (
          <button className={styles.revealBtn} onClick={onReveal} id={`reveal-hint-${number}`}>
            <span className={styles.revealIcon}>✨</span>
            Show Hint {number}
          </button>
        ) : (
          <p className={styles.lockedText}>Reveal the previous hint first</p>
        )}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Main component
// ---------------------------------------------------------------------------

export default function HintPanel({ hints }) {
  const [revealedCount, setRevealedCount] = useState(1); // hint 1 always revealed

  const handleRevealNext = useCallback(() => {
    setRevealedCount((c) => Math.min(c + 1, hints.length));
  }, [hints.length]);

  if (!hints || hints.length === 0) return null;

  const safeHints = hints.slice(0, 3);
  const total     = safeHints.length;
  const allShown  = revealedCount >= total;

  return (
    <div className={styles.panel}>
      {/* Panel header */}
      <div className={styles.header}>
        <div className={styles.headerLeft}>
          <span className={styles.headerIcon} aria-hidden="true">💡</span>
          <span className={styles.headerTitle}>Progressive Hints</span>
        </div>
        <div className={styles.progress}>
          <span className={styles.progressText}>
            {revealedCount} of {total} revealed
          </span>
          <div className={styles.progressBar}>
            {safeHints.map((_, i) => (
              <div
                key={i}
                className={`${styles.progressDot} ${i < revealedCount ? styles.progressDotFilled : ''}`}
              />
            ))}
          </div>
        </div>
      </div>

      {/* Hint cards */}
      <div className={styles.hintList}>
        {safeHints.map((text, i) => (
          <HintCard
            key={i}
            index={i}
            text={text}
            isRevealed={i < revealedCount}
            isNext={i === revealedCount}
            onReveal={handleRevealNext}
          />
        ))}
      </div>

      {/* All-revealed message */}
      {allShown && (
        <div className={styles.allRevealedBanner}>
          🎉 All hints revealed. Try applying them to your code!
        </div>
      )}
    </div>
  );
}
