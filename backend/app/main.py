"""
main.py — FastAPI backend entry point for Code Mentor Agent (Module 7).

Wires the LangGraph pipeline, SQLite memory layer, and FAISS vector store
into a production-ready async HTTP API.

Startup sequence (lifespan)
---------------------------
1. Create SQLite tables (idempotent).
2. Load the FAISS index + sentence-transformer model into memory.
3. Yield — application is now ready to serve requests.

Endpoints
---------
POST /submit                — Run the full mentor pipeline on submitted code.
GET  /hints/{session_id}    — Retrieve stored hints for a past session.
GET  /history/{session_id}  — Full run history for a session.
GET  /weaknesses/{session_id} — Top recurring error patterns.
GET  /health                — Liveness / readiness probe.
"""

from __future__ import annotations

import logging
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from app.config import MAX_RETRY_ATTEMPTS
from app.graph import run_graph
from app.memory.session_memory import get_session_memory
from app.memory.weakness_store import get_weakness_store
from app.rag.vector_store import get_vector_store

logger = logging.getLogger(__name__)

_APP_VERSION: str = "1.0.0"
_start_time: float = 0.0   # set in lifespan, used by /health


# ---------------------------------------------------------------------------
# Lifespan (startup + shutdown)
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ARG001
    """Modern FastAPI lifespan context manager.

    Replaces the deprecated ``@app.on_event("startup")`` pattern.
    All initialisation runs before ``yield``; teardown (if any) runs after.
    """
    global _start_time
    _start_time = time.monotonic()

    logger.info("=" * 60)
    logger.info("Code Mentor Agent v%s — starting up …", _APP_VERSION)
    logger.info("=" * 60)

    # ── LangSmith Tracing ──────────────────────────────────────────────────
    try:
        from app.tracing import setup_tracing
        setup_tracing()
    except Exception as exc:
        logger.error("LangSmith: setup failed — %s", exc)

    # ── SQLite tables ──────────────────────────────────────────────────────
    try:
        mem = get_session_memory()
        await mem.init_db()

        ws = get_weakness_store()
        await ws.init_db()

        logger.info("SQLite: sessions + weaknesses tables ready.")
    except Exception as exc:
        logger.critical("SQLite initialisation failed — cannot start: %s", exc)
        raise   # abort startup; Railway/Docker will restart the container

    # ── FAISS + sentence-transformer ──────────────────────────────────────
    try:
        store = get_vector_store()
        logger.info(
            "FAISS: vector store loaded — %d vectors indexed.", store.size
        )
        if store.size == 0:
            logger.warning(
                "FAISS index is empty. Run: python -m app.rag.seed_data "
                "to populate it with seed error/fix pairs."
            )
    except Exception as exc:
        # Non-fatal: RAG will return empty context but the pipeline still works
        logger.error("FAISS: could not load vector store — %s", exc)

    logger.info("Startup complete. Accepting requests.")
    logger.info("=" * 60)

    yield

    # ── Shutdown ───────────────────────────────────────────────────────────
    logger.info("Code Mentor Agent shutting down.")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Code Mentor Agent",
    description=(
        "Autonomous multi-agent AI system that executes, evaluates, "
        "and self-corrects student code using a LangGraph pipeline."
    ),
    version=_APP_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic request / response models
# ---------------------------------------------------------------------------


class CodeSubmitRequest(BaseModel):
    """Payload for the ``POST /submit`` endpoint.

    Attributes:
        code:            Source code to run (required, non-empty).
        language:        Programming language — must be one of the languages
                         supported by Judge0 (python, javascript, java, c++).
        expected_output: Optional string the user expects the program to print.
                         When omitted, the evaluator passes if the code runs
                         without errors.
        session_id:      Client-supplied UUID for session continuity.
                         Auto-generated as a v4 UUID when not provided.
    """

    code: str = Field(..., min_length=1, description="Source code to execute.")
    language: str = Field(..., min_length=1, description="Programming language.")
    expected_output: str = Field(
        default="",
        description="Expected stdout (optional).",
    )
    session_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Session UUID — auto-generated if omitted.",
    )

    @field_validator("language")
    @classmethod
    def normalise_language(cls, v: str) -> str:
        """Lower-case and strip the language string."""
        return v.lower().strip()

    @field_validator("code")
    @classmethod
    def strip_code(cls, v: str) -> str:
        """Strip leading/trailing whitespace from the code block."""
        stripped = v.strip()
        if not stripped:
            raise ValueError("code must not be empty or whitespace only.")
        return stripped


class CodeSubmitResponse(BaseModel):
    """Response payload for the ``POST /submit`` endpoint.

    Attributes:
        session_id:       Echo of the session UUID.
        result:           ``"pass"`` — code executed correctly.
                          ``"fail"`` — code failed, retries remain.
                          ``"max_attempts"`` — all retries exhausted.
        final_code:       The code that was last executed (may be patched).
        stdout:           Captured standard output from the last run.
        attempts_taken:   Number of executor → evaluator cycles completed.
        hints:            Progressive hints (non-empty when result is
                          ``"max_attempts"`` or intent was ``"hint"``).
        diagnosis:        Structured error analysis dict (empty on pass).
        execution_time_ms: Wall-clock time for the full graph run in ms.
        final_response:   Human-readable markdown summary.
        run_id:           LangSmith run ID for this execution.
        langsmith_url:    Optional clickable LangSmith URL for trace debugging.
    """

    session_id: str
    result: str
    final_code: str
    stdout: str
    language: str = ""
    attempts_taken: int
    hints: list[str]
    diagnosis: dict[str, Any]
    execution_time_ms: float
    final_response: str
    run_id: str
    langsmith_url: str | None = None


class HintsResponse(BaseModel):
    """Response for ``GET /hints/{session_id}``."""

    session_id: str
    hints: list[str]
    result: str
    language: str
    created_at: str


class HistoryEntry(BaseModel):
    """One row from the sessions table."""

    session_id: str
    code: str
    language: str
    result: str
    attempts_taken: int
    diagnosis: dict[str, Any]
    hints: list[str]
    created_at: str


class HistoryResponse(BaseModel):
    """Response for ``GET /history/{session_id}``."""

    session_id: str
    total_runs: int
    runs: list[HistoryEntry]


class WeaknessEntry(BaseModel):
    """One weakness record."""

    error_type: str
    language: str
    frequency: int
    first_seen: str
    last_seen: str


class WeaknessResponse(BaseModel):
    """Response for ``GET /weaknesses/{session_id}``."""

    session_id: str
    top_errors: list[WeaknessEntry]


class HealthResponse(BaseModel):
    """Response for ``GET /health``."""

    status: str
    version: str
    uptime_seconds: float


class ErrorResponse(BaseModel):
    """Structured error payload returned by exception handlers."""

    error: str
    detail: str


# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------


@app.exception_handler(Exception)
async def global_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Catch-all handler — logs the full traceback, returns opaque 500.

    Internal error details are deliberately withheld from the client to
    prevent information leakage.
    """
    logger.error(
        "Unhandled exception on %s %s:\n%s",
        request.method,
        request.url,
        traceback.format_exc(),
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal server error",
            "detail": "An unexpected error occurred. Please try again later.",
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(
    request: Request, exc: HTTPException
) -> JSONResponse:
    """Convert FastAPI ``HTTPException`` to the standard :class:`ErrorResponse` shape."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail, "detail": str(exc.detail)},
    )


# ---------------------------------------------------------------------------
# Helper: map final graph state → CodeSubmitResponse
# ---------------------------------------------------------------------------


def _determine_result(final_state: dict[str, Any]) -> str:
    """Decide the ``result`` string from the final graph state.

    Args:
        final_state: The dict returned by :func:`~app.graph.run_graph`.

    Returns:
        ``"pass"``, ``"fail"``, or ``"max_attempts"``.
    """
    evaluation_result: str = final_state.get("evaluation_result", "fail")

    if evaluation_result == "pass":
        return "pass"

    # The hint_node only runs when retries are exhausted OR intent == "hint",
    # so a non-empty hints list reliably signals max-attempts was reached.
    hints: list[str] = final_state.get("hints") or []
    attempt_count: int = final_state.get("attempt_count", 0)

    if hints or attempt_count >= MAX_RETRY_ATTEMPTS:
        return "max_attempts"

    return "fail"


def _build_response(
    final_state: dict[str, Any],
    graph_time_ms: float,
) -> CodeSubmitResponse:
    """Construct a :class:`CodeSubmitResponse` from the final graph state.

    Args:
        final_state:   Dict returned by :func:`~app.graph.run_graph`.
        graph_time_ms: Total wall-clock time for the graph run in milliseconds.

    Returns:
        A fully populated :class:`CodeSubmitResponse`.
    """
    from app.tracing import get_run_url
    run_id: str = final_state.get("run_id", "")
    langsmith_url: str | None = get_run_url(run_id) if run_id else None

    return CodeSubmitResponse(
        session_id=final_state.get("session_id", ""),
        result=_determine_result(final_state),
        final_code=final_state.get("code", ""),
        stdout=final_state.get("stdout", ""),
        language=final_state.get("language", ""),
        attempts_taken=final_state.get("attempt_count", 0),
        hints=final_state.get("hints") or [],
        diagnosis=final_state.get("diagnosis") or {},
        execution_time_ms=round(
            final_state.get("execution_time", 0.0) * 1000, 2
        ) or round(graph_time_ms, 2),
        final_response=final_state.get("final_response", ""),
        run_id=run_id,
        langsmith_url=langsmith_url,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post(
    "/submit",
    response_model=CodeSubmitResponse,
    status_code=status.HTTP_200_OK,
    summary="Submit code for execution and evaluation",
    tags=["mentor"],
)
async def submit_code(request: CodeSubmitRequest) -> CodeSubmitResponse:
    """Run the full Code Mentor Agent pipeline on the submitted code.

    **Flow**:
    1. Build the initial ``MentorState`` from the request.
    2. Call :func:`~app.graph.run_graph` — this drives the LangGraph machine
       through router → executor → evaluator → (retry loop or hints) → memory.
    3. Map the final state to a :class:`CodeSubmitResponse` and return it.

    Args:
        request: Validated :class:`CodeSubmitRequest` payload.

    Returns:
        :class:`CodeSubmitResponse` with the pipeline outcome.

    Raises:
        HTTPException 422: On Pydantic validation failure (auto-raised by FastAPI).
        HTTPException 500: On any unhandled internal error (via global handler).
    """
    logger.info(
        "POST /submit  session_id=%s  language=%s  code_len=%d",
        request.session_id, request.language, len(request.code),
    )

    input_state: dict[str, Any] = {
        "code":            request.code,
        "language":        request.language,
        "expected_output": request.expected_output,
        "session_id":      request.session_id,
    }

    t0 = time.monotonic()
    try:
        final_state: dict[str, Any] = await run_graph(input_state)
    except ValueError as exc:
        # Raised by run_graph for missing/invalid input fields
        logger.warning("POST /submit validation error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )
    graph_time_ms = (time.monotonic() - t0) * 1000

    response = _build_response(final_state, graph_time_ms)

    logger.info(
        "POST /submit done  session_id=%s  result=%s  attempts=%d  time=%.0fms",
        response.session_id, response.result,
        response.attempts_taken, graph_time_ms,
    )
    return response


@app.get(
    "/hints/{session_id}",
    response_model=HintsResponse,
    summary="Retrieve progressive hints for a past session",
    tags=["mentor"],
)
async def get_hints(session_id: str) -> HintsResponse:
    """Return the progressive hints generated during a previous pipeline run.

    Hints are stored in SQLite by :func:`~app.memory.session_memory.memory_node`
    at the end of every graph execution.

    Args:
        session_id: UUID of the session whose hints to retrieve.

    Returns:
        :class:`HintsResponse` with the stored hints list.

    Raises:
        HTTPException 404: If no session record exists for *session_id*.
    """
    mem = get_session_memory()
    session = await mem.get_session(session_id)

    if session is None:
        logger.warning("GET /hints/%s — session not found.", session_id)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )

    return HintsResponse(
        session_id=session_id,
        hints=session.get("hints") or [],
        result=session.get("result", "unknown"),
        language=session.get("language", "unknown"),
        created_at=session.get("created_at", ""),
    )


@app.get(
    "/history/{session_id}",
    response_model=HistoryResponse,
    summary="Return full run history for a session",
    tags=["mentor"],
)
async def get_history(session_id: str) -> HistoryResponse:
    """Return every pipeline run logged under *session_id*.

    Each POST /submit call appends a new row to the sessions table.
    This endpoint returns all of them, newest first.

    Args:
        session_id: UUID of the session to query.

    Returns:
        :class:`HistoryResponse` with a list of :class:`HistoryEntry` records.

    Raises:
        HTTPException 404: If no records exist for *session_id*.
    """
    mem = get_session_memory()
    records = await mem.get_session_history(session_id)

    if not records:
        logger.warning("GET /history/%s — no records found.", session_id)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No history found for session '{session_id}'.",
        )

    runs = [
        HistoryEntry(
            session_id=r.get("session_id", ""),
            code=r.get("code", ""),
            language=r.get("language", "unknown"),
            result=r.get("result", "unknown"),
            attempts_taken=r.get("attempts_taken", 0),
            diagnosis=r.get("diagnosis") or {},
            hints=r.get("hints") or [],
            created_at=r.get("created_at", ""),
        )
        for r in records
    ]

    return HistoryResponse(
        session_id=session_id,
        total_runs=len(runs),
        runs=runs,
    )


@app.get(
    "/weaknesses/{session_id}",
    response_model=WeaknessResponse,
    summary="Return top recurring error patterns for a session",
    tags=["mentor"],
)
async def get_weaknesses(session_id: str) -> WeaknessResponse:
    """Return the 5 most frequent error types encountered in *session_id*.

    Weakness data is recorded by :func:`~app.memory.session_memory.memory_node`
    after every failed pipeline run.

    Args:
        session_id: UUID of the session to analyse.

    Returns:
        :class:`WeaknessResponse` with up to 5 :class:`WeaknessEntry` items.
        Returns an empty list (not 404) if no failures have been recorded yet —
        this is a valid state for a session that has only had passing runs.
    """
    ws = get_weakness_store()
    top = await ws.get_top_errors(session_id, limit=5)

    entries = [
        WeaknessEntry(
            error_type=w.get("error_type", "Unknown"),
            language=w.get("language", "unknown"),
            frequency=w.get("frequency", 0),
            first_seen=w.get("first_seen", ""),
            last_seen=w.get("last_seen", ""),
        )
        for w in top
    ]

    return WeaknessResponse(session_id=session_id, top_errors=entries)


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness / readiness probe",
    tags=["system"],
)
async def health_check() -> HealthResponse:
    """Return the current application status.

    Used by Railway, Docker, or any load balancer as a health probe.

    Returns:
        :class:`HealthResponse` with ``status="ok"``, version, and uptime.
    """
    uptime = round(time.monotonic() - _start_time, 2)
    return HealthResponse(
        status="ok",
        version=_APP_VERSION,
        uptime_seconds=uptime,
    )
