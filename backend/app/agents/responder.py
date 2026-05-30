"""
responder.py — Responder Agent for Code Mentor Agent.

Assembles the final human-readable markdown response from state fields.
Stub implementation — full logic added in a later module.
"""

from __future__ import annotations

import logging
from typing import Any

from app.state import MentorState

logger = logging.getLogger(__name__)


async def responder_node(state: MentorState) -> dict[str, Any]:
    """LangGraph node — build the final response string sent to the user.

    Args:
        state: Current :class:`~app.state.MentorState` snapshot.

    Returns:
        Partial state update with ``final_response`` containing a
        human-readable markdown summary.
    """
    logger.info("responder_node: assembling final response.")
    evaluation_result: str = state.get("evaluation_result", "unknown")
    stdout: str = state.get("stdout", "")
    hints: list[str] = state.get("hints", [])
    attempt_count: int = state.get("attempt_count", 0)

    if evaluation_result == "pass":
        response = (
            f"✅ **Your code executed successfully** after {attempt_count} "
            f"attempt(s).\n\n**Output:**\n```\n{stdout}\n```"
        )
    elif hints:
        hints_md = "\n".join(f"{i + 1}. {h}" for i, h in enumerate(hints))
        response = (
            f"❌ **Code could not be fixed automatically** after {attempt_count} "
            f"attempt(s).\n\n**Progressive Hints:**\n{hints_md}"
        )
    else:
        error: str = state.get("error_message", "Unknown error.")
        response = (
            f"❌ **Execution failed** (attempt {attempt_count}).\n\n"
            f"**Error:**\n```\n{error}\n```"
        )

    return {"final_response": response}
