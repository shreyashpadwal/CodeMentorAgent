"""
hint.py — Hint Agent for Code Mentor Agent (Module 4).

Generates exactly 3 progressively specific hints using Llama 3.1 8B
(``GROQ_MODEL_SMALL``).  Hints are ordered from vague-conceptual to
near-solution so students can stop reading once they've found enough guidance.

Hint levels
-----------
hint_1 (conceptual)    — What general concept or principle is being violated.
hint_2 (specific)      — Which line, variable, or function to focus on.
hint_3 (near-solution) — What exactly needs to change (without writing the answer).
"""

from __future__ import annotations

import logging
from typing import Any

from app.config import GROQ_MODEL_SMALL, groq_client
from app.state import MentorState
from app.utils import call_groq, extract_json

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT: str = """\
You are a patient and encouraging programming tutor.

A student has submitted code that is failing. Your job is to help them learn \
by providing THREE progressive hints — each one more specific than the last.

Hint levels:
  hint_1 (CONCEPTUAL)    — Mention only the concept or category of mistake. \
Do NOT reference any specific code.
  hint_2 (SPECIFIC)      — Point to the specific function, variable, or line \
number involved. Do NOT reveal the fix.
  hint_3 (NEAR-SOLUTION) — Describe exactly what must change in plain English. \
Do NOT write code or give the corrected line.

Rules:
• Keep each hint to 1–2 sentences.
• Do NOT write any code, corrected expressions, or pseudo-code.
• Do NOT give away the full answer — learning comes from discovering it.
• Be encouraging and constructive in tone.

Respond with ONLY a valid JSON object — no prose, no markdown:
{
  "hint_1": "<conceptual hint>",
  "hint_2": "<specific hint>",
  "hint_3": "<near-solution hint>"
}"""

# ---------------------------------------------------------------------------
# Fallback hint generator (no LLM required)
# ---------------------------------------------------------------------------


def _build_fallback_hints(
    language: str,
    error_message: str,
    diagnosis: dict[str, Any],
) -> list[str]:
    """Generate minimal placeholder hints when the LLM is unavailable.

    Args:
        language:      Programming language.
        error_message: Raw error / traceback text.
        diagnosis:     Structured diagnosis dict (may be empty).

    Returns:
        List of exactly 3 hint strings.
    """
    error_type: str = diagnosis.get("error_type") or "an error"
    line_num = diagnosis.get("line_number")
    root_cause: str = diagnosis.get("root_cause", "")

    hint_1 = (
        f"Your {language} code contains {error_type}. "
        f"Review the relevant concept in the language documentation."
    )
    hint_2 = (
        f"Focus on {'line ' + str(line_num) if line_num else 'the area flagged in the traceback'}. "
        f"Look carefully at the logic there."
    )
    hint_3 = (
        root_cause[:200]
        if root_cause
        else "Check variable names, types, and off-by-one indexing in the problematic section."
    )
    return [hint_1, hint_2, hint_3]


# ---------------------------------------------------------------------------
# LangGraph node
# ---------------------------------------------------------------------------


async def hint_node(state: MentorState) -> dict[str, Any]:
    """LangGraph node — generate 3 progressive hints for the student.

    Called either when the self-correction loop is exhausted
    (``attempt_count >= MAX_RETRY_ATTEMPTS``) or when the Router classified
    the intent as ``"hint"``.

    Args:
        state: Current :class:`~app.state.MentorState` snapshot.

    Returns:
        Partial state update::

            {"hints": ["<hint_1>", "<hint_2>", "<hint_3>"]}
    """
    code: str          = state.get("code", "")
    language: str      = state.get("language", "unknown")
    error_message: str = state.get("error_message", "")
    diagnosis: dict    = state.get("diagnosis", {})
    attempt_count: int = state.get("attempt_count", 0)

    # Summarise context for the LLM
    diag_summary = ""
    if diagnosis:
        diag_summary = (
            f"\nError type: {diagnosis.get('error_type', 'Unknown')}"
            f"\nLine: {diagnosis.get('line_number', 'unknown')}"
            f"\nRoot cause: {diagnosis.get('root_cause', '')[:300]}"
        )

    user_content: str = (
        f"Language: {language}\n"
        f"Attempts made: {attempt_count}\n\n"
        f"Failing code:\n{code[:2000]}\n\n"
        f"Error output:\n{error_message[:1000] or '(no error captured)'}"
        f"{diag_summary}"
    )

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]

    try:
        content, _usage = await call_groq(
            client=groq_client,
            model=GROQ_MODEL_SMALL,
            messages=messages,
            temperature=0.4,   # slightly creative for pedagogical variety
            max_tokens=512,
        )

        parsed = extract_json(content)
        hints: list[str] = [
            str(parsed.get("hint_1", "")),
            str(parsed.get("hint_2", "")),
            str(parsed.get("hint_3", "")),
        ]

        # Ensure we always have exactly 3 non-empty hints
        fallback = _build_fallback_hints(language, error_message, diagnosis)
        hints = [h if h.strip() else fallback[i] for i, h in enumerate(hints)]

        logger.info(
            "hint_node: generated 3 hints for language=%s  attempt=%d",
            language, attempt_count,
        )

    except Exception as exc:
        logger.error(
            "hint_node: LLM call failed (%s) — using fallback hints.", exc
        )
        hints = _build_fallback_hints(language, error_message, diagnosis)

    return {"hints": hints}
