"""
diagnoser.py — Diagnoser Agent for Code Mentor Agent (Module 4).

Performs structured error analysis using Llama 3.3 70B
(``GROQ_MODEL_LARGE``).  Returns a Pydantic-validated ``Diagnosis`` model
stored in ``state["diagnosis"]``.

Diagnosis fields
----------------
error_type             — Category of error (SyntaxError, IndexError, …).
line_number            — Source line where the error originated (or null).
root_cause             — Technical explanation of *why* the error occurred.
suggested_fix_approach — Step-by-step strategy for correcting the error.
severity               — ``critical`` | ``high`` | ``medium`` | ``low``.
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app.config import GROQ_MODEL_LARGE, groq_client
from app.state import MentorState
from app.utils import call_groq, extract_json

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pydantic model for structured diagnosis
# ---------------------------------------------------------------------------


class Diagnosis(BaseModel):
    """Structured error diagnosis produced by the Diagnoser agent.

    Attributes:
        error_type:             Python/JS/Java/C++ error class name.
        line_number:            1-based source line number, or ``None``.
        root_cause:             Technical explanation of the failure.
        suggested_fix_approach: Ordered fix strategy for the Patcher.
        severity:               Qualitative severity level.
    """

    error_type: str = Field(default="Unknown", description="Error class / type name.")
    line_number: int | None = Field(default=None, description="1-based line number or null.")
    root_cause: str = Field(
        default="Could not determine root cause.",
        description="Why the error occurred.",
    )
    suggested_fix_approach: str = Field(
        default="Review the error and correct the code.",
        description="How to fix it (used by the Patcher).",
    )
    severity: str = Field(
        default="high",
        description="critical | high | medium | low",
    )


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT: str = """\
You are a senior software engineer and expert debugger.

You will be given:
  • The source code that failed
  • The full error message / traceback
  • The programming language

Your task: Perform a precise, technical root-cause analysis and output a structured \
JSON diagnosis.

Guidelines:
• Be specific — name the exact variable, function, or expression causing the failure.
• If you can determine the line number from the traceback, include it.
• The "suggested_fix_approach" should give the Patcher agent concrete steps.
• Severity levels: "critical" (crash/security), "high" (logic/runtime), \
"medium" (warning/performance), "low" (style).

Respond with ONLY a valid JSON object — no prose, no markdown fences:
{
  "error_type":             "<error class, e.g. IndexError>",
  "line_number":            <integer or null>,
  "root_cause":             "<technical explanation>",
  "suggested_fix_approach": "<ordered fix steps>",
  "severity":               "<critical|high|medium|low>"
}"""


# ---------------------------------------------------------------------------
# LangGraph node
# ---------------------------------------------------------------------------


async def diagnoser_node(state: MentorState) -> dict[str, Any]:
    """LangGraph node — produce a structured error diagnosis.

    Calls Llama 3.3 70B and validates the response against the
    :class:`Diagnosis` Pydantic model.  Falls back to a sensible default
    diagnosis on any failure so the pipeline can continue.

    Args:
        state: Current :class:`~app.state.MentorState` snapshot.

    Returns:
        Partial state update::

            {"diagnosis": {error_type, line_number, root_cause,
                           suggested_fix_approach, severity}}
    """
    code: str          = state.get("code", "")
    language: str      = state.get("language", "unknown")
    error_message: str = state.get("error_message", "No error message captured.")

    user_content: str = (
        f"Language: {language}\n\n"
        f"Source code:\n```\n{code[:3000]}\n```\n\n"
        f"Error message / traceback:\n```\n{error_message[:2000]}\n```"
    )

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]

    # Default diagnosis used as fallback
    fallback = Diagnosis(
        error_type="Unknown",
        line_number=None,
        root_cause=error_message[:500] if error_message else "Unknown error.",
        suggested_fix_approach="Review the error traceback and correct the highlighted lines.",
        severity="high",
    )

    try:
        content, _usage = await call_groq(
            client=groq_client,
            model=GROQ_MODEL_LARGE,
            messages=messages,
            temperature=0.2,   # slight creativity for analysis
            max_tokens=512,
        )

        raw_dict = extract_json(content)

        try:
            diagnosis = Diagnosis.model_validate(raw_dict)
        except ValidationError as ve:
            logger.warning(
                "diagnoser_node: Pydantic validation failed (%s) — using raw dict.", ve
            )
            # Merge raw dict with defaults for any missing keys
            diagnosis = Diagnosis(
                error_type=raw_dict.get("error_type", fallback.error_type),
                line_number=raw_dict.get("line_number"),
                root_cause=raw_dict.get("root_cause", fallback.root_cause),
                suggested_fix_approach=raw_dict.get(
                    "suggested_fix_approach", fallback.suggested_fix_approach
                ),
                severity=raw_dict.get("severity", fallback.severity),
            )

        logger.info(
            "diagnoser_node: error_type=%s  line=%s  severity=%s",
            diagnosis.error_type, diagnosis.line_number, diagnosis.severity,
        )

    except Exception as exc:
        logger.error(
            "diagnoser_node: LLM call or JSON parse failed (%s) — using fallback diagnosis.",
            exc,
        )
        diagnosis = fallback

    return {"diagnosis": diagnosis.model_dump()}
