"""
config.py — Centralised configuration for Code Mentor Agent.

Loads all settings from environment variables via python-dotenv,
exposes typed constants and helper mappings used across the system.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Bootstrap: load .env before anything else reads os.environ
# ---------------------------------------------------------------------------

_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=_ENV_FILE, override=False)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------


def _require(var: str) -> str:
    """Return the value of *var* from the environment, raising a clear
    ``RuntimeError`` if it is absent or empty.

    Args:
        var: Name of the environment variable.

    Returns:
        The non-empty string value of the variable.

    Raises:
        RuntimeError: If the variable is missing or blank.
    """
    value = os.getenv(var, "").strip()
    if not value:
        raise RuntimeError(
            f"Required environment variable '{var}' is not set. "
            f"Copy backend/.env.example to backend/.env and fill in your keys."
        )
    return value


def _optional(var: str, default: str = "") -> str:
    """Return the value of *var* from the environment, falling back to
    *default* if it is absent or empty.

    Args:
        var: Name of the environment variable.
        default: Fallback value when the variable is unset.

    Returns:
        The variable's value or *default*.
    """
    return os.getenv(var, default).strip() or default


# ---------------------------------------------------------------------------
# LLM — Groq
# ---------------------------------------------------------------------------

GROQ_API_KEY: str = _require("GROQ_API_KEY")

#: Fast, small model — used by Router, Evaluator, Hint agents.
GROQ_MODEL_SMALL: str = "llama-3.1-8b-instant"

#: Powerful, large model — used by Diagnoser and Patcher agents.
GROQ_MODEL_LARGE: str = "llama-3.3-70b-versatile"

# ---------------------------------------------------------------------------
# Code Execution — Judge0
# ---------------------------------------------------------------------------

JUDGE0_BASE_URL: str = _optional(
    "JUDGE0_BASE_URL", "https://ce.judge0.com"
)

#: Maximum time (seconds) to wait for a Judge0 submission result.
JUDGE0_POLL_TIMEOUT: int = int(_optional("JUDGE0_POLL_TIMEOUT", "30"))

#: Mapping from canonical language name → Judge0 language ID.
JUDGE0_LANGUAGE_IDS: dict[str, int] = {
    "python": 71,
    "javascript": 63,
    "java": 62,
    "c++": 54,
}

# ---------------------------------------------------------------------------
# Observability — LangSmith
# ---------------------------------------------------------------------------

LANGSMITH_API_KEY: str = _optional("LANGSMITH_API_KEY")
LANGSMITH_PROJECT: str = _optional("LANGSMITH_PROJECT", "code-mentor-agent")
LANGSMITH_ENDPOINT: str = _optional(
    "LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"
)

LANGCHAIN_TRACING_V2: str = "true"

# Set environment variables at startup so LangGraph / LangChain pick them up automatically.
if LANGSMITH_API_KEY:
    os.environ["LANGCHAIN_TRACING_V2"] = LANGCHAIN_TRACING_V2
    os.environ["LANGCHAIN_API_KEY"] = LANGSMITH_API_KEY
    os.environ["LANGCHAIN_PROJECT"] = LANGSMITH_PROJECT
    os.environ["LANGCHAIN_ENDPOINT"] = LANGSMITH_ENDPOINT
    logger.info("LangSmith tracing enabled for project '%s'.", LANGSMITH_PROJECT)
else:
    logger.info("LANGSMITH_API_KEY not set — tracing disabled.")

# ---------------------------------------------------------------------------
# Self-correction loop
# ---------------------------------------------------------------------------

#: Maximum number of code-fix retry attempts before giving up and returning hints.
MAX_RETRY_ATTEMPTS: int = int(_optional("MAX_RETRY_ATTEMPTS", "3"))

# ---------------------------------------------------------------------------
# Storage paths
# ---------------------------------------------------------------------------

_BACKEND_DIR = Path(__file__).resolve().parent.parent

#: Path to the FAISS index directory on disk.
FAISS_INDEX_PATH: str = _optional(
    "FAISS_INDEX_PATH",
    str(_BACKEND_DIR / "data" / "faiss_index"),
)

#: Path to the SQLite database file used for session memory.
SQLITE_DB_PATH: str = _optional(
    "SQLITE_DB_PATH",
    str(_BACKEND_DIR / "data" / "mentor_memory.db"),
)

# Ensure data directory exists so SQLite / FAISS don't fail on first run.
Path(FAISS_INDEX_PATH).parent.mkdir(parents=True, exist_ok=True)
Path(SQLITE_DB_PATH).parent.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Logging — configure once at import time
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# ---------------------------------------------------------------------------
# Shared Groq async client — import this in every agent, do NOT construct new
# clients per-file (avoids duplicate connection pools and key duplication).
# ---------------------------------------------------------------------------

from groq import AsyncGroq  # noqa: E402 — import after logging setup

#: Module-level singleton.  All LLM agents call: ``from app.config import groq_client``
groq_client: AsyncGroq = AsyncGroq(api_key=GROQ_API_KEY)
