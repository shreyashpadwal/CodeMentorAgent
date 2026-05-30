"""
patcher.py — Patcher Agent for Code Mentor Agent (Module 4).

Generates a corrected version of the failing code using Llama 3.3 70B
(``GROQ_MODEL_LARGE``).  The patch is stored in ``state["patch"]`` where the
Executor Agent will pick it up on the next retry iteration.

Inputs consumed from state
--------------------------
code          — Current (broken) source code.
language      — Programming language.
diagnosis     — Structured :class:`~app.agents.diagnoser.Diagnosis` dict.
rag_context   — Retrieved similar error/fix examples from FAISS (may be empty).
attempt_count — Current attempt index (incremented here).

Output
------
The LLM is instructed to return ONLY the complete fixed source code — no
markdown fences, no explanations, no added comments.  :func:`strip_code_fences`
is applied as a safety net in case the model ignores the instruction.
"""

from __future__ import annotations

import logging
from typing import Any

from app.config import GROQ_MODEL_LARGE, groq_client
from app.state import MentorState
from app.utils import call_groq, strip_code_fences

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT: str = """\
You are an expert code repair specialist.

You will receive:
  • Broken source code in a given programming language
  • A structured error diagnosis (error type, line number, root cause, fix approach)
  • Optionally: similar error/fix examples retrieved from a knowledge base

Your task: Return the COMPLETE fixed source code.

Critical rules — failure to follow these will break the pipeline:
1. Output ONLY the raw source code — nothing else.
2. NO markdown code fences (no ``` anywhere).
3. NO explanatory comments, no "# Fixed:" annotations.
4. NO prose, no introductory sentences.
5. The code must be complete and runnable — do not truncate or use placeholders.
6. Apply ONLY the minimal change necessary to fix the diagnosed error."""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_user_message(
    code: str,
    language: str,
    diagnosis: dict[str, Any],
    rag_context: str,
) -> str:
    """Format the user message sent to the Patcher LLM.

    Args:
        code:        Broken source code.
        language:    Programming language name.
        diagnosis:   Structured diagnosis dict from the Diagnoser.
        rag_context: Retrieved examples from FAISS (empty string if none).

    Returns:
        Formatted user message string.
    """
    diag_text = (
        f"Error type:    {diagnosis.get('error_type', 'Unknown')}\n"
        f"Line number:   {diagnosis.get('line_number', 'Unknown')}\n"
        f"Root cause:    {diagnosis.get('root_cause', 'N/A')}\n"
        f"Fix approach:  {diagnosis.get('suggested_fix_approach', 'N/A')}\n"
        f"Severity:      {diagnosis.get('severity', 'N/A')}"
    )

    rag_section = (
        f"\n\nSimilar fixes from knowledge base:\n{rag_context[:1500]}"
        if rag_context.strip()
        else ""
    )

    return (
        f"Language: {language}\n\n"
        f"Broken code:\n{code[:3000]}\n\n"
        f"Error diagnosis:\n{diag_text}"
        f"{rag_section}\n\n"
        f"Return the complete fixed {language} code now:"
    )


# ---------------------------------------------------------------------------
# LangGraph node
# ---------------------------------------------------------------------------


async def patcher_node(state: MentorState) -> dict[str, Any]:
    """LangGraph node — generate a fixed version of the failing code.

    Also increments ``attempt_count`` to track how many patch cycles have
    been applied.  The executor node will detect the non-empty ``patch``
    field, run it, and clear it after promoting it to ``code``.

    Args:
        state: Current :class:`~app.state.MentorState` snapshot.

    Returns:
        Partial state update::

            {
                "patch":         "<complete fixed source code>",
                "attempt_count": <attempt_count + 1>
            }

        On failure the original code is returned as the patch so the
        pipeline does not stall — the evaluator will detect it as a fail
        on the next iteration.
    """
    code: str         = state.get("code", "")
    language: str     = state.get("language", "unknown")
    diagnosis: dict   = state.get("diagnosis", {})
    rag_context: str  = state.get("rag_context", "")

    user_content = _build_user_message(code, language, diagnosis, rag_context)

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]

    patch: str = code   # safe fallback — original code

    try:
        content, _usage = await call_groq(
            client=groq_client,
            model=GROQ_MODEL_LARGE,
            messages=messages,
            temperature=0.2,     # small amount of creativity for code generation
            max_tokens=4096,     # allow full file rewrites
        )

        # Strip fences even if the model ignored the system prompt
        patch = strip_code_fences(content)

        if not patch.strip():
            logger.warning(
                "patcher_node: LLM returned empty patch — falling back to original code."
            )
            patch = code

        logger.info(
            "patcher_node: patch generated — length=%d chars",
            len(patch),
        )

    except Exception as exc:
        logger.error(
            "patcher_node: LLM call failed (%s) — returning original code as patch.",
            exc,
        )
        patch = code   # will cause evaluator to fail again → exhausts retries

    return {
        "patch": patch,
    }
