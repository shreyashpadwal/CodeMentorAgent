/**
 * CodeEditor.jsx — Monaco-powered code editor with language selector.
 *
 * Props:
 *   onSubmit(code, language, expectedOutput) — called when user clicks Run
 *   isLoading  — disables controls while a submission is in flight
 */

import { useState, useCallback, useRef } from 'react';
import Editor from '@monaco-editor/react';
import styles from './CodeEditor.module.css';

// ---------------------------------------------------------------------------
// Language configuration
// ---------------------------------------------------------------------------

const LANGUAGES = [
  { id: 'python',     label: 'Python',     icon: '🐍', monaco: 'python'     },
  { id: 'javascript', label: 'JavaScript', icon: '⚡', monaco: 'javascript' },
  { id: 'java',       label: 'Java',       icon: '☕', monaco: 'java'       },
  { id: 'c++',        label: 'C++',        icon: '⚙️', monaco: 'cpp'        },
];

const STARTER_CODE = {
  python:     '# Write your Python code here\nprint("Hello, World!")\n',
  javascript: '// Write your JavaScript code here\nconsole.log("Hello, World!");\n',
  java: (
    'public class Main {\n' +
    '    public static void main(String[] args) {\n' +
    '        System.out.println("Hello, World!");\n' +
    '    }\n' +
    '}\n'
  ),
  'c++': (
    '#include <iostream>\nusing namespace std;\n\n' +
    'int main() {\n' +
    '    cout << "Hello, World!" << endl;\n' +
    '    return 0;\n' +
    '}\n'
  ),
};

// ---------------------------------------------------------------------------
// Monaco theme (defined once on first mount)
// ---------------------------------------------------------------------------

let themeRegistered = false;

const defineCustomTheme = (monaco) => {
  if (themeRegistered) return;
  themeRegistered = true;
  monaco.editor.defineTheme('mentor-dark', {
    base: 'vs-dark',
    inherit: true,
    rules: [
      { token: 'comment', foreground: '4a5568', fontStyle: 'italic' },
      { token: 'keyword', foreground: '818cf8' },
      { token: 'string',  foreground: '34d399' },
      { token: 'number',  foreground: 'fb923c' },
    ],
    colors: {
      'editor.background':             '#0d0d1a',
      'editor.foreground':             '#e2e8f0',
      'editor.lineHighlightBackground':'#ffffff0a',
      'editor.selectionBackground':    '#6366f130',
      'editorCursor.foreground':       '#818cf8',
      'editorLineNumber.foreground':   '#334155',
      'editorLineNumber.activeForeground': '#6366f1',
      'editor.inactiveSelectionBackground': '#6366f118',
      'scrollbarSlider.background':    '#ffffff10',
      'scrollbarSlider.hoverBackground': '#ffffff1a',
    },
  });
};

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

export default function CodeEditor({ onSubmit, isLoading }) {
  const [language, setLanguage]         = useState('python');
  const [code, setCode]                 = useState(STARTER_CODE.python);
  const [expectedOutput, setExpected]   = useState('');
  const [showExpected, setShowExpected] = useState(false);
  const editorRef = useRef(null);

  // Keep editor value in sync when language changes
  const handleLanguageChange = useCallback((langId) => {
    setLanguage(langId);
    setCode(STARTER_CODE[langId] ?? '');
  }, []);

  const handleEditorMount = useCallback((editor) => {
    editorRef.current = editor;
    editor.focus();
  }, []);

  const handleSubmit = useCallback(() => {
    const currentCode = editorRef.current?.getValue() ?? code;
    if (!currentCode.trim()) return;
    onSubmit(currentCode, language, expectedOutput);
  }, [code, language, expectedOutput, onSubmit]);

  const monacoLang = LANGUAGES.find((l) => l.id === language)?.monaco ?? 'python';

  return (
    <div className={styles.wrapper}>
      {/* ── Top toolbar ── */}
      <div className={styles.toolbar}>
        <div className={styles.langTabs}>
          {LANGUAGES.map((lang) => (
            <button
              key={lang.id}
              className={`${styles.langTab} ${language === lang.id ? styles.langTabActive : ''}`}
              onClick={() => handleLanguageChange(lang.id)}
              disabled={isLoading}
              title={lang.label}
            >
              <span className={styles.langIcon}>{lang.icon}</span>
              <span className={styles.langLabel}>{lang.label}</span>
            </button>
          ))}
        </div>

        <div className={styles.toolbarRight}>
          <span className={styles.charCount}>
            {code.length} chars
          </span>
        </div>
      </div>

      {/* ── Monaco Editor ── */}
      <div className={styles.editorContainer}>
        <Editor
          height="100%"
          language={monacoLang}
          value={code}
          onChange={(val) => setCode(val ?? '')}
          theme="mentor-dark"
          beforeMount={defineCustomTheme}
          onMount={handleEditorMount}
          loading={
            <div className={styles.editorLoading}>
              <div className={styles.loadingDots}>
                <span /><span /><span />
              </div>
              Loading editor…
            </div>
          }
          options={{
            minimap:            { enabled: false },
            fontSize:           14,
            fontFamily:         "'JetBrains Mono', monospace",
            fontLigatures:      true,
            lineNumbers:        'on',
            roundedSelection:   true,
            scrollBeyondLastLine: false,
            automaticLayout:    true,
            padding:            { top: 16, bottom: 16 },
            cursorBlinking:     'smooth',
            cursorSmoothCaretAnimation: 'on',
            smoothScrolling:    true,
            bracketPairColorization: { enabled: true },
            renderLineHighlight: 'all',
            overviewRulerBorder: false,
            scrollbar: {
              verticalScrollbarSize: 6,
              horizontalScrollbarSize: 6,
            },
          }}
        />
      </div>

      {/* ── Expected output accordion ── */}
      <div className={styles.expectedSection}>
        <button
          className={styles.expectedToggle}
          onClick={() => setShowExpected((s) => !s)}
        >
          <span className={`${styles.chevron} ${showExpected ? styles.chevronOpen : ''}`}>
            ›
          </span>
          Expected Output
          <span className={styles.optionalBadge}>optional</span>
        </button>

        {showExpected && (
          <textarea
            className={styles.expectedTextarea}
            placeholder="What should the program print? Leave blank to skip output comparison."
            value={expectedOutput}
            onChange={(e) => setExpected(e.target.value)}
            rows={3}
            spellCheck={false}
          />
        )}
      </div>

      {/* ── Submit button ── */}
      <div className={styles.footer}>
        <button
          className={styles.submitBtn}
          onClick={handleSubmit}
          disabled={isLoading || !code.trim()}
          id="submit-code-btn"
        >
          {isLoading ? (
            <>
              <span className={styles.spinner} aria-hidden="true" />
              Analysing…
            </>
          ) : (
            <>
              <span className={styles.runIcon} aria-hidden="true">▶</span>
              Run Code
            </>
          )}
        </button>
      </div>
    </div>
  );
}
