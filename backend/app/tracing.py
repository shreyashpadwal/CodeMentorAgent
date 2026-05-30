"""
tracing.py — LangSmith Tracing configuration and utilities for Code Mentor Agent.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable

from langsmith import Client, traceable

from app.config import (
    LANGSMITH_API_KEY,
    LANGSMITH_ENDPOINT,
    LANGSMITH_PROJECT,
)

logger = logging.getLogger(__name__)


def setup_tracing() -> None:
    """Set all required LangSmith environment variables from config.

    Validates that the API key is present before enabling.
    """
    if LANGSMITH_API_KEY:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = LANGSMITH_API_KEY
        os.environ["LANGCHAIN_PROJECT"] = LANGSMITH_PROJECT
        os.environ["LANGCHAIN_ENDPOINT"] = LANGSMITH_ENDPOINT
        logger.info("LangSmith tracing enabled for project '%s'.", LANGSMITH_PROJECT)
    else:
        logger.info("LANGSMITH_API_KEY not set — LangSmith tracing is disabled.")


def get_run_url(run_id: str) -> str | None:
    """Return the LangSmith run URL string for a given run ID.

    If tracing is disabled or API key is missing, returns None.
    """
    if not LANGSMITH_API_KEY or not run_id:
        return None
    try:
        client = Client(api_key=LANGSMITH_API_KEY, api_url=LANGSMITH_ENDPOINT)
        return client.get_run_url(run_id=run_id)
    except Exception as exc:
        logger.warning("Failed to generate LangSmith run URL via client: %s", exc)
        return (
            f"https://smith.langchain.com/o/default/projects/p/{run_id}"
            f"?project={LANGSMITH_PROJECT}"
        )


def trace_agent(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator to wrap individual agent functions with a named span in LangSmith.

    Compatible with both sync and async agent node functions.
    """
    return traceable(name=name, run_type="chain")
