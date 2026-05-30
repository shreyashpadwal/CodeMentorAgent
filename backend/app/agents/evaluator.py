"""
evaluator.py — Evaluator Agent for Code Mentor Agent (Module 4).

Acts as an LLM-as-judge using Llama 3.1 8B (``GROQ_MODEL_SMALL``).

Evaluation strategy
-------------------
1. **With expected output** — Compare the actual ``stdout`` to
   ``expected_output`` (whitespace-normalised).  The LLM is asked to judge
   semantic equivalence, not byte-exact equality.
2. **Without expected output** — Pass if ``error_message`` is empty
   (i.e. the code ran without any errors), otherwise fail.  A lightweight
   LLM confirmation call is still made to guard against silent wrong answers.
"""

from __future__ import annotations

import logging
from typing import Any

from app.config import GROQ_MODEL_SMALL, groq_client
from app.state import MentorState
from app.utils import call_groq, extract_json

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT_WITH_EXPECTED: str = """\
You are a strict automated code output evaluator.

Your task: Decide whether the program's actual output matches the expected output.

Rules:
1. Compare semantically, not byte-for-byte. Minor trailing whitespace or newline \
differences are ACCEPTABLE.
2. If the actual output conveys the same information as the expected output, rule as PASS.
3. If there is a runtime or compile error, ALWAYS rule as FAIL regardless of expected output.
4. Be strict: incorrect values, wrong order, or missing lines mean FAIL.

Respond with ONLY a valid JSON object — no prose, no markdown:
{"result": "pass" | "fail", "reasoning": "<one sentence explaining your decision>"}"""

_SYSTEM_PROMPT_NO_EXPECTED: str = """\
You are an automated code execution validator.

The user did not provide expected output. Evaluate whether the code ran successfully:
• PASS if: there are no errors and the program produced some output or exited cleanly.
• FAIL if: there is any compile error, runtime error, or the stderr is non-empty.

Respond with ONLY a valid JSON object — no prose, no markdown:
{"result": "pass" | "fail", "reasoning": "<one sentence explaining your decision>"}"""


# ---------------------------------------------------------------------------
# LangGraph node
# ---------------------------------------------------------------------------


async def evaluator_node(state: MentorState) -> dict[str, Any]:
    """LangGraph node — judge execution output as pass or fail.

    Increments ``attempt_count`` so the :func:`~app.graph.should_retry`
    edge function knows how many cycles have completed.

    Args:
        state: Current :class:`~app.state.MentorState` snapshot.

    Returns:
        Partial state update::

            {
                "evaluation_result": "pass" | "fail",
                "attempt_count":     <previous_count + 1>
            }
    """
    code: str           = state.get("code", "")
    language: str       = state.get("language", "unknown")
    stdout: str         = state.get("stdout", "")
    error_message: str  = state.get("error_message", "")
    expected_output: str = state.get("expected_output", "").strip()
    attempt_count: int  = state.get("attempt_count", 0)

    # ── Fast-path: non-LLM heuristic when there is an obvious error ───────
    # If there is a compile/runtime error we know it's a fail already.
    # Still call the LLM so we get a reasoning string, but log the shortcut.
    has_error: bool = bool(error_message.strip())

    if expected_output:
        system_prompt = _SYSTEM_PROMPT_WITH_EXPECTED
        user_content = (
            f"Language: {language}\n\n"
            f"Code:\n{code[:1500]}\n\n"
            f"Expected output:\n{expected_output}\n\n"
            f"Actual stdout:\n{stdout or '(empty)'}\n\n"
            f"Stderr / Error:\n{error_message or '(none)'}"
        )
    else:
        system_prompt = _SYSTEM_PROMPT_NO_EXPECTED
        user_content = (
            f"Language: {language}\n\n"
            f"Code:\n{code[:1500]}\n\n"
            f"Stdout:\n{stdout or '(empty)'}\n\n"
            f"Stderr / Error:\n{error_message or '(none)'}"
        )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_content},
    ]

    result: str = "fail"
    reasoning: str = ""

    try:
        content, _usage = await call_groq(
            client=groq_client,
            model=GROQ_MODEL_SMALL,
            messages=messages,
            temperature=0.1,
            max_tokens=128,
        )

        parsed = extract_json(content)
        raw_result: str = str(parsed.get("result", "fail")).lower()
        reasoning = str(parsed.get("reasoning", ""))

        result = "pass" if raw_result == "pass" else "fail"

        # Safety override: if there's a clear error, never allow a pass
        if has_error and result == "pass":
            logger.warning(
                "evaluator_node: LLM returned 'pass' but error_message is non-empty. "
                "Overriding to 'fail'. Reasoning: %s",
                reasoning,
            )
            result = "fail"

    except Exception as exc:
        logger.error(
            "evaluator_node: LLM call failed (%s) — falling back to heuristic evaluation.",
            exc,
        )
        result = "fail" if has_error else "pass"
        reasoning = "Heuristic fallback (LLM unavailable)."

    new_attempt_count = attempt_count + 1

    logger.info(
        "evaluator_node: result=%s  attempt=%d  has_error=%s  reasoning=%s",
        result, new_attempt_count, has_error, reasoning[:120],
    )

    return {
        "evaluation_result": result,
        "attempt_count": new_attempt_count,
    }
