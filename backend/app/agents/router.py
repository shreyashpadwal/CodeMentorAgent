"""
router.py — Router Agent for Code Mentor Agent (Module 4).

Classifies user intent into one of four categories using Llama 3.1 8B
(``GROQ_MODEL_SMALL``).  This is the first node in the LangGraph pipeline
and determines which execution path the state machine will follow.

Intent categories
-----------------
execute  — Run and evaluate the submitted code.
hint     — Provide progressive hints without running new code.
explain  — Explain a concept, algorithm, or piece of code.
general  — Any other request (e.g. "what is recursion?").
"""

from __future__ import annotations

import logging
from typing import Any

from app.config import GROQ_MODEL_SMALL, groq_client
from app.state import MentorState
from app.utils import call_groq, extract_json

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_VALID_INTENTS: frozenset[str] = frozenset({"execute", "hint", "explain", "general"})

_SYSTEM_PROMPT: str = """\
You are an intent classifier for a code mentoring AI system.

Given the user's programming language, submitted code, and any accompanying \
message, classify their primary intent into EXACTLY ONE of these categories:

  "execute"  — The user wants their code run, tested, or verified for correctness.
  "hint"     — The user is stuck and wants guided hints without executing code.
  "explain"  — The user wants a concept, algorithm, or code snippet explained.
  "general"  — Any other request that does not fit the above categories.

Rules:
• If code is present with no other instructions, default to "execute".
• If the user says "hint", "help me", "I'm stuck", classify as "hint".
• If the user asks "what is", "how does", "explain", classify as "explain".
• Your confidence should reflect how certain you are (0.0 = unsure, 1.0 = certain).

Respond with ONLY a valid JSON object — no prose, no markdown fences:
{"intent": "<execute|hint|explain|general>", "confidence": <0.0–1.0>}"""


# ---------------------------------------------------------------------------
# LangGraph node
# ---------------------------------------------------------------------------


async def router_node(state: MentorState) -> dict[str, Any]:
    """LangGraph node — classify the user's intent using Llama 8B.

    Reads ``state["code"]`` and ``state["language"]`` to build the
    classification prompt.  On any LLM failure the node falls back to
    ``"execute"`` so the pipeline can continue rather than crashing.

    Args:
        state: Current :class:`~app.state.MentorState` snapshot.

    Returns:
        Partial state update::

            {
                "router_intent": "execute" | "hint" | "explain" | "general"
            }
    """
    code: str = state.get("code", "").strip()
    language: str = state.get("language", "unknown")

    # Build a concise user message — truncate very long submissions
    user_content: str = (
        f"Language: {language}\n\n"
        f"Code (first 2000 chars):\n{code[:2000]}"
    )

    messages = [
        {"role": "system",  "content": _SYSTEM_PROMPT},
        {"role": "user",    "content": user_content},
    ]

    try:
        content, _usage = await call_groq(
            client=groq_client,
            model=GROQ_MODEL_SMALL,
            messages=messages,
            temperature=0.1,   # near-deterministic for classification
            max_tokens=64,     # tiny response expected
        )

        parsed = extract_json(content)
        intent: str = str(parsed.get("intent", "execute")).lower()
        confidence: float = float(parsed.get("confidence", 0.9))

        if intent not in _VALID_INTENTS:
            logger.warning(
                "router_node: LLM returned unknown intent '%s' — defaulting to 'execute'.",
                intent,
            )
            intent = "execute"

        logger.info(
            "router_node: intent=%s  confidence=%.2f  language=%s",
            intent, confidence, language,
        )

    except Exception as exc:
        logger.error(
            "router_node: classification failed (%s) — defaulting to 'execute'.",
            exc,
        )
        intent = "execute"

    return {"router_intent": intent}
