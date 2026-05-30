"""
session_memory.py — Session Memory Agent for Code Mentor Agent (Module 6).

Provides async SQLite-backed persistence for every pipeline run.
Each invocation of the LangGraph graph produces one ``sessions`` row that
records the code submitted, the language, whether it passed or failed, how
many retry attempts were needed, and the final error diagnosis.

Class hierarchy
---------------
``SessionMemory``   — CRUD for the ``sessions`` table.
``memory_node``     — LangGraph node; calls both ``SessionMemory`` and
                      ``WeaknessStore`` at the tail end of every pipeline run.

Database file
-------------
Located at ``SQLITE_DB_PATH`` from :mod:`app.config` (default:
``backend/data/mentor_memory.db``).

Table: sessions
---------------
Column            Type     Notes
----------------  -------  -------------------------------------------
id                INTEGER  Primary key, auto-increment.
session_id        TEXT     UUID assigned per user session.
code              TEXT     The final code that was submitted / patched.
language          TEXT     Canonical language name.
result            TEXT     ``"pass"`` or ``"fail"``.
attempts_taken    INTEGER  Total evaluator cycles completed.
diagnosis_json    TEXT     JSON-serialised diagnosis dict (nullable).
hints_json        TEXT     JSON-serialised list of progressive hints (nullable).
created_at        TEXT     ISO-8601 UTC timestamp.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

import aiosqlite

from app.config import SQLITE_DB_PATH
from app.state import MentorState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# SessionMemory class
# ---------------------------------------------------------------------------


class SessionMemory:
    """Async SQLite-backed store for Code Mentor Agent session records.

    All public methods open a fresh connection via ``aiosqlite`` and close it
    automatically, making the class safe to use in any async context without
    explicit lifecycle management.

    Args:
        db_path: Absolute path to the SQLite database file.
                 Defaults to :data:`app.config.SQLITE_DB_PATH`.
    """

    def __init__(self, db_path: str = SQLITE_DB_PATH) -> None:
        self.db_path: str = db_path

    # ── Schema ──────────────────────────────────────────────────────────────

    async def init_db(self) -> None:
        """Create the ``sessions`` table and supporting index if absent.

        Idempotent — safe to call on every application start.

        Raises:
            aiosqlite.Error: On unexpected SQLite errors.
        """
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id             INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id     TEXT    NOT NULL,
                    code           TEXT    NOT NULL,
                    language       TEXT    NOT NULL,
                    result         TEXT    NOT NULL,
                    attempts_taken INTEGER NOT NULL DEFAULT 0,
                    diagnosis_json TEXT,
                    hints_json     TEXT,
                    created_at     TEXT    NOT NULL
                )
            """)
            # Add hints_json column to existing DBs created before this version
            try:
                await db.execute(
                    "ALTER TABLE sessions ADD COLUMN hints_json TEXT"
                )
                await db.commit()
                logger.info("SessionMemory.init_db: migrated — added hints_json column.")
            except Exception:
                pass  # Column already exists — safe to ignore
            # Index on session_id for fast per-session queries
            await db.execute("""
                CREATE INDEX IF NOT EXISTS idx_sessions_session_id
                ON sessions (session_id)
            """)
            # Index on result + created_at for analytics queries
            await db.execute("""
                CREATE INDEX IF NOT EXISTS idx_sessions_result_created
                ON sessions (result, created_at)
            """)
            await db.commit()
        logger.info("SessionMemory.init_db: 'sessions' table ready at %s.", self.db_path)

    # ── Write ────────────────────────────────────────────────────────────────

    async def save_session(
        self,
        session_id: str,
        code: str,
        language: str,
        result: str,
        attempts: int,
        diagnosis: dict[str, Any] | None = None,
        hints: list[str] | None = None,
    ) -> None:
        """Persist a single pipeline run to the ``sessions`` table.

        Args:
            session_id: UUID identifying the user session.
            code:       Final source code (after patching, if any).
            language:   Canonical language name, e.g. ``"python"``.
            result:     ``"pass"`` or ``"fail"``.
            attempts:   Number of executor → evaluator cycles completed.
            diagnosis:  Structured diagnosis dict from the Diagnoser agent
                        (``None`` when execution passed on the first try).
            hints:      Progressive hints list from the Hint agent
                        (``None`` when execution passed).

        Raises:
            aiosqlite.Error: On unexpected SQLite errors.
        """
        created_at: str = datetime.now(timezone.utc).isoformat()
        diagnosis_json: str | None = (
            json.dumps(diagnosis, ensure_ascii=False) if diagnosis else None
        )
        hints_json: str | None = (
            json.dumps(hints, ensure_ascii=False) if hints else None
        )

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO sessions
                    (session_id, code, language, result,
                     attempts_taken, diagnosis_json, hints_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, code, language, result,
                 attempts, diagnosis_json, hints_json, created_at),
            )
            await db.commit()

        logger.info(
            "SessionMemory.save_session: session_id=%s  result=%s  attempts=%d  hints=%d",
            session_id, result, attempts, len(hints) if hints else 0,
        )

    # ── Read ─────────────────────────────────────────────────────────────────

    async def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Retrieve the most recent record for *session_id*.

        Args:
            session_id: UUID of the session to look up.

        Returns:
            A dict with all column values (``diagnosis_json`` is
            deserialised back to a Python dict), or ``None`` if no record
            exists for this session.

        Raises:
            aiosqlite.Error: On unexpected SQLite errors.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT * FROM sessions
                WHERE session_id = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (session_id,),
            )
            row = await cursor.fetchone()

        if row is None:
            return None

        return self._deserialise_row(dict(row))

    async def get_session_history(
        self,
        session_id: str,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Return ALL records for *session_id*, newest first.

        Unlike :meth:`get_session` which returns only the most recent row,
        this method returns every pipeline run logged for the session — useful
        for the ``/history`` API endpoint.

        Args:
            session_id: UUID of the session to query.
            limit:      Maximum rows to return (default 50).

        Returns:
            List of session dicts ordered newest-first.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT * FROM sessions
                WHERE session_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (session_id, limit),
            )
            rows = await cursor.fetchall()

        return [self._deserialise_row(dict(r)) for r in rows]

    def _deserialise_row(self, record: dict[str, Any]) -> dict[str, Any]:
        """Deserialise JSON columns in a raw SQLite row dict.

        Converts ``diagnosis_json`` → ``diagnosis`` and
        ``hints_json`` → ``hints`` in place.

        Args:
            record: Raw dict from aiosqlite (may contain JSON string columns).

        Returns:
            The same dict with JSON columns decoded to Python objects.
        """
        if record.get("diagnosis_json"):
            try:
                record["diagnosis"] = json.loads(record["diagnosis_json"])
            except json.JSONDecodeError:
                record["diagnosis"] = {}
        else:
            record["diagnosis"] = {}

        if record.get("hints_json"):
            try:
                record["hints"] = json.loads(record["hints_json"])
            except json.JSONDecodeError:
                record["hints"] = []
        else:
            record["hints"] = []

        return record

    async def get_recent_sessions(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return the *limit* most recently created session records.

        Args:
            limit: Maximum number of rows to return (default 10).

        Returns:
            List of session dicts ordered newest-first with JSON columns
            deserialised to Python objects.

        Raises:
            aiosqlite.Error: On unexpected SQLite errors.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT * FROM sessions
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = await cursor.fetchall()

        return [self._deserialise_row(dict(r)) for r in rows]

    async def get_sessions_by_result(
        self,
        result: str,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Return recent sessions filtered by pass/fail result.

        Args:
            result: ``"pass"`` or ``"fail"``.
            limit:  Maximum rows to return.

        Returns:
            List of matching session dicts ordered newest-first.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT * FROM sessions
                WHERE result = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (result, limit),
            )
            rows = await cursor.fetchall()

        return [dict(row) for row in rows]


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_session_memory: SessionMemory | None = None


def get_session_memory() -> SessionMemory:
    """Return the module-level :class:`SessionMemory` singleton.

    Returns:
        Shared :class:`SessionMemory` instance.
    """
    global _session_memory
    if _session_memory is None:
        _session_memory = SessionMemory()
    return _session_memory


# ---------------------------------------------------------------------------
# LangGraph node
# ---------------------------------------------------------------------------


async def memory_node(state: MentorState) -> dict[str, Any]:
    """LangGraph node — persist the completed pipeline run to SQLite.

    This is a **write-only side-effect node** positioned at the very end of
    the graph (before ``END``).  It saves the session record and records any
    diagnosed error type in the :class:`~app.memory.weakness_store.WeaknessStore`
    so the system can track per-session weakness patterns over time.

    Failures are caught and logged rather than propagated — a storage error
    must never crash a pipeline run that has already produced a response.

    Args:
        state: Final :class:`~app.state.MentorState` snapshot.

    Returns:
        Empty dict — this node does not modify graph state.
    """
    # Inline import avoids any potential circular import with weakness_store
    from app.memory.weakness_store import get_weakness_store  # noqa: PLC0415

    session_id:  str            = state.get("session_id", "unknown")
    code:        str            = state.get("code", "")
    language:    str            = state.get("language", "unknown")
    result:      str            = state.get("evaluation_result", "unknown")
    attempts:    int            = state.get("attempt_count", 0)
    diagnosis:   dict[str, Any] = state.get("diagnosis") or {}
    hints:       list[str]      = state.get("hints") or []

    # ── Persist session record ────────────────────────────────────────────
    try:
        mem = get_session_memory()
        await mem.init_db()   # no-op if table already exists
        await mem.save_session(
            session_id=session_id,
            code=code,
            language=language,
            result=result,
            attempts=attempts,
            diagnosis=diagnosis if diagnosis else None,
            hints=hints if hints else None,
        )
    except Exception as exc:
        logger.error(
            "memory_node: failed to save session (session_id=%s) — %s",
            session_id, exc,
        )

    # ── Record weakness pattern (only on failed runs with a known error) ──
    error_type: str = diagnosis.get("error_type", "")
    if result == "fail" and error_type and error_type.lower() not in ("", "unknown"):
        try:
            ws = get_weakness_store()
            await ws.init_db()
            await ws.record_error(
                session_id=session_id,
                error_type=error_type,
                language=language,
            )
            logger.info(
                "memory_node: recorded weakness session_id=%s  error_type=%s.",
                session_id, error_type,
            )
        except Exception as exc:
            logger.error(
                "memory_node: failed to record weakness (session_id=%s) — %s",
                session_id, exc,
            )

    logger.info(
        "memory_node: done  session_id=%s  result=%s  attempts=%d",
        session_id, result, attempts,
    )
    return {}
