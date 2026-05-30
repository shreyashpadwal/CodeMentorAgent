"""
executor.py — Executor Agent for Code Mentor Agent (Module 2).

Submits source code to the Judge0 Cloud API, polls for the result, and
returns a structured ``ExecutorResult``.  No LLM is used in this agent.

Judge0 status IDs (subset):
    1  — In Queue
    2  — Processing
    3  — Accepted          (exit_code 0, no stderr)
    4  — Wrong Answer
    5  — Time Limit Exceeded
    6  — Compilation Error
    7–12 — Runtime errors  (SIGSEGV, SIGFPE, …)
    13 — Internal Error
    14 — Exec Format Error
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx
from pydantic import BaseModel, computed_field

from app.config import (
    JUDGE0_BASE_URL,
    JUDGE0_LANGUAGE_IDS,
    JUDGE0_POLL_TIMEOUT,
)
from app.state import MentorState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_POLL_INTERVAL: float = 1.0        # seconds between status checks
_MAX_POLL_ATTEMPTS: int = 30       # 30 × 1 s = 30 s max wait
_IN_PROGRESS_STATUS_IDS: set[int] = {1, 2}  # In Queue, Processing

_JUDGE0_HEADERS: dict[str, str] = {
    "Content-Type": "application/json",
}

# Human-readable labels for Judge0 status IDs
_STATUS_LABELS: dict[int, str] = {
    1:  "In Queue",
    2:  "Processing",
    3:  "Accepted",
    4:  "Wrong Answer",
    5:  "Time Limit Exceeded",
    6:  "Compilation Error",
    7:  "Runtime Error (SIGSEGV)",
    8:  "Runtime Error (SIGXFSZ)",
    9:  "Runtime Error (SIGFPE)",
    10: "Runtime Error (SIGABRT)",
    11: "Runtime Error (NZEC)",
    12: "Runtime Error (Other)",
    13: "Internal Error",
    14: "Exec Format Error",
}

# Status IDs that indicate a compilation failure (distinct from runtime)
_COMPILE_ERROR_STATUS_IDS: set[int] = {6}


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------


class ExecutorResult(BaseModel):
    """Structured result returned from a Judge0 code execution.

    Attributes:
        stdout:         Captured standard output (may be empty).
        stderr:         Captured standard error (may be empty).
        exit_code:      Process exit code; 0 means success.
        compile_output: Compiler diagnostics; non-empty only for compiled langs
                        or when a compilation error occurs.
        execution_time: Wall-clock time in seconds as reported by Judge0.
        status:         Human-readable Judge0 status label.
        status_id:      Numeric Judge0 status identifier.
        is_compile_error: ``True`` when the failure is at compile time.
    """

    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    compile_output: str = ""
    execution_time: float = 0.0
    status: str = "Unknown"
    status_id: int = 0

    @computed_field  # type: ignore[misc]
    @property
    def is_success(self) -> bool:
        """``True`` when the submission was accepted with exit code 0."""
        return self.exit_code == 0 and self.status_id == 3

    @computed_field  # type: ignore[misc]
    @property
    def is_compile_error(self) -> bool:
        """``True`` when Judge0 reports a compilation failure."""
        return self.status_id in _COMPILE_ERROR_STATUS_IDS

    @computed_field  # type: ignore[misc]
    @property
    def error_summary(self) -> str:
        """Single string combining the most relevant error output."""
        parts: list[str] = []
        if self.compile_output:
            parts.append(f"[Compile Error]\n{self.compile_output}")
        if self.stderr:
            parts.append(f"[Stderr]\n{self.stderr}")
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Core async functions
# ---------------------------------------------------------------------------


async def _create_submission(
    client: httpx.AsyncClient,
    language_id: int,
    source_code: str,
    stdin: str,
) -> str:
    """Create a Judge0 submission and return the token.

    Args:
        client:      Shared ``httpx.AsyncClient`` with auth headers set.
        language_id: Judge0 language identifier from the config mapping.
        source_code: The source code to execute.
        stdin:       Optional standard input to pipe to the program.

    Returns:
        The submission token string used for subsequent status polls.

    Raises:
        httpx.HTTPStatusError: On non-2xx HTTP responses.
        RuntimeError:          If the response body does not contain a token.
    """
    url = f"{JUDGE0_BASE_URL}/submissions"
    params = {"base64_encoded": "false", "wait": "false"}
    payload: dict[str, Any] = {
        "language_id": language_id,
        "source_code": source_code,
        "stdin": stdin,
    }

    logger.debug("POST %s  language_id=%d", url, language_id)
    response = await client.post(url, json=payload, params=params)
    response.raise_for_status()

    data: dict[str, Any] = response.json()
    logger.debug("Submission response: %s", data)

    token: str | None = data.get("token")
    if not token:
        raise RuntimeError(
            f"Judge0 did not return a submission token. Response: {data}"
        )
    logger.info("Submission created — token=%s", token)
    return token


async def _poll_submission(
    client: httpx.AsyncClient,
    token: str,
) -> dict[str, Any]:
    """Poll a Judge0 submission until it leaves the processing queue.

    Args:
        client: Shared ``httpx.AsyncClient`` with auth headers set.
        token:  Submission token returned by :func:`_create_submission`.

    Returns:
        Final Judge0 submission object as a dictionary.

    Raises:
        TimeoutError: If the submission does not complete within the
                      configured poll window.
        httpx.HTTPStatusError: On non-2xx HTTP responses.
    """
    url = f"{JUDGE0_BASE_URL}/submissions/{token}"
    params = {"base64_encoded": "false"}

    for attempt in range(1, _MAX_POLL_ATTEMPTS + 1):
        logger.debug("Poll attempt %d/%d for token=%s", attempt, _MAX_POLL_ATTEMPTS, token)
        response = await client.get(url, params=params)
        response.raise_for_status()

        data: dict[str, Any] = response.json()
        status_id: int = data.get("status", {}).get("id", 0)
        status_desc: str = data.get("status", {}).get("description", "Unknown")

        logger.debug(
            "token=%s  attempt=%d  status_id=%d  status=%s",
            token, attempt, status_id, status_desc,
        )

        if status_id not in _IN_PROGRESS_STATUS_IDS:
            logger.info(
                "Submission complete — token=%s  status=%s  status_id=%d",
                token, status_desc, status_id,
            )
            return data

        await asyncio.sleep(_POLL_INTERVAL)

    raise TimeoutError(
        f"Judge0 submission (token={token}) did not complete within "
        f"{_MAX_POLL_ATTEMPTS} polling attempts ({_MAX_POLL_ATTEMPTS}s)."
    )


def _parse_result(raw: dict[str, Any]) -> ExecutorResult:
    """Parse a raw Judge0 response dictionary into an ``ExecutorResult``.

    Args:
        raw: Dictionary returned by the Judge0 GET submission endpoint.

    Returns:
        A fully populated :class:`ExecutorResult` instance.
    """
    status_obj: dict[str, Any] = raw.get("status") or {}
    status_id: int = status_obj.get("id", 0)
    status_label: str = _STATUS_LABELS.get(status_id, status_obj.get("description", "Unknown"))

    # Judge0 returns None for fields that are empty — normalise to ""
    stdout: str = raw.get("stdout") or ""
    stderr: str = raw.get("stderr") or ""
    compile_output: str = raw.get("compile_output") or ""
    exit_code_raw = raw.get("exit_code")
    exit_code: int = int(exit_code_raw) if exit_code_raw is not None else (0 if status_id == 3 else 1)
    time_raw = raw.get("time")
    execution_time: float = float(time_raw) if time_raw else 0.0

    return ExecutorResult(
        stdout=stdout,
        stderr=stderr,
        exit_code=exit_code,
        compile_output=compile_output,
        execution_time=execution_time,
        status=status_label,
        status_id=status_id,
    )


async def submit_code(
    code: str,
    language: str,
    stdin: str = "",
) -> ExecutorResult:
    """Submit source code to Judge0 and return the execution result.

    This is the primary public interface for the Executor Agent.  It handles
    the full lifecycle: language mapping → submission creation → polling →
    result parsing.

    Args:
        code:     The source code string to execute.
        language: Canonical language name (case-insensitive), e.g.
                  ``"python"``, ``"javascript"``, ``"java"``, ``"c++"``.
        stdin:    Optional standard input to pass to the running program.

    Returns:
        An :class:`ExecutorResult` with all output fields populated.

    Raises:
        ValueError:  If *language* is not in the configured language map.
        TimeoutError: If Judge0 does not respond within the poll window.
        httpx.HTTPStatusError: On API-level errors from Judge0.
        httpx.RequestError:    On network-level connectivity failures.
    """
    lang_key = language.lower().strip()
    language_id = JUDGE0_LANGUAGE_IDS.get(lang_key)
    if language_id is None:
        supported = ", ".join(JUDGE0_LANGUAGE_IDS.keys())
        raise ValueError(
            f"Unsupported language '{language}'. "
            f"Supported languages: {supported}"
        )

    logger.info(
        "Executing code — language=%s  language_id=%d  code_length=%d chars",
        lang_key, language_id, len(code),
    )

    timeout = httpx.Timeout(
        connect=10.0,
        read=float(JUDGE0_POLL_TIMEOUT),
        write=10.0,
        pool=5.0,
    )

    try:
        async with httpx.AsyncClient(
            headers=_JUDGE0_HEADERS,
            timeout=timeout,
        ) as client:
            token = await _create_submission(client, language_id, code, stdin)
            raw = await _poll_submission(client, token)
            result = _parse_result(raw)

    except httpx.HTTPStatusError as exc:
        logger.error(
            "Judge0 HTTP error %d for %s: %s",
            exc.response.status_code, exc.request.url, exc.response.text,
        )
        raise
    except httpx.RequestError as exc:
        logger.error("Judge0 network error: %s", exc)
        raise
    except TimeoutError:
        logger.error("Judge0 polling timed out for language=%s", lang_key)
        raise

    logger.info(
        "Execution complete — status=%s  is_success=%s  time=%.3fs",
        result.status, result.is_success, result.execution_time,
    )
    return result


# ---------------------------------------------------------------------------
# LangGraph node
# ---------------------------------------------------------------------------


async def executor_node(state: MentorState) -> dict[str, Any]:
    """LangGraph node — execute the current code and update graph state.

    Uses ``state["patch"]`` as the code source if a Patcher has produced a
    fix; otherwise falls back to the original ``state["code"]``.  This means
    the same node handles both first-run execution and retry execution after
    a patch has been applied.

    Args:
        state: Current :class:`~app.state.MentorState` snapshot.

    Returns:
        Partial state update dict consumed by LangGraph.  Fields updated:
        ``stdout``, ``error_message``, ``execution_status``,
        ``execution_time``, and — when a patch exists — ``code`` (so the
        patched code becomes the new canonical code for subsequent agents).
    """
    # If the patcher produced a fix, run that; otherwise run the original code
    code_to_run: str = state.get("patch") or state.get("code", "")
    language: str = state.get("language", "python")
    expected_input: str = ""  # stdin not exposed in current UI — reserved

    updates: dict[str, Any] = {}

    # Promote the patch to become the active code (for downstream agents)
    if state.get("patch"):
        updates["code"] = code_to_run
        updates["patch"] = ""   # clear after applying
        logger.info("Executor: running patched code (attempt %d).", state.get("attempt_count", 0))
    else:
        logger.info("Executor: running original code.")

    try:
        result: ExecutorResult = await submit_code(code_to_run, language, stdin=expected_input)
    except ValueError as exc:
        # Unsupported language — surface immediately without retry
        logger.error("Executor: unsupported language — %s", exc)
        updates.update(
            stdout="",
            error_message=str(exc),
            evaluation_result="fail",
        )
        return updates
    except (TimeoutError, httpx.RequestError, httpx.HTTPStatusError) as exc:
        logger.error("Executor: API failure — %s", exc)
        updates.update(
            stdout="",
            error_message=f"Code execution service error: {exc}",
            evaluation_result="fail",
        )
        return updates

    updates.update(
        stdout=result.stdout,
        error_message=result.error_summary,   # empty string when is_success
        execution_status=result.status,
        execution_time=result.execution_time,
    )

    logger.debug("executor_node updates: %s", updates)
    return updates
