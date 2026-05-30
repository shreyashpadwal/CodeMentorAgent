"""
weakness_store.py — Error-pattern tracker for Code Mentor Agent (Module 6).

Maintains a running tally of which error types a student encounters most
often.  This data can be used by future agents to personalise hints, surface
targeted exercises, or generate a diagnostic report at the end of a session.

Class
-----
``WeaknessStore`` — async SQLite CRUD for the ``weaknesses`` table.

Upsert strategy
---------------
SQLite 3.24+ ``ON CONFLICT … DO UPDATE`` (``UPSERT``) is used.  A
``UNIQUE(session_id, error_type)`` constraint ensures each student/error pair
has exactly one row.  On conflict the ``frequency`` counter is incremented
and ``last_seen`` is updated.  Python 3.11 ships with SQLite ≥ 3.39, so this
syntax is always available.

Table: weaknesses
-----------------
Column      Type     Notes
----------  -------  ---------------------------------------------------
id          INTEGER  Primary key, auto-increment.
session_id  TEXT     UUID of the user session.
error_type  TEXT     Error class name, e.g. ``"IndexError"``.
language    TEXT     Canonical language name.
frequency   INTEGER  How many times this error has occurred.
first_seen  TEXT     ISO-8601 UTC timestamp of first occurrence.
last_seen   TEXT     ISO-8601 UTC timestamp of most recent occurrence.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import aiosqlite

from app.config import SQLITE_DB_PATH

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# WeaknessStore class
# ---------------------------------------------------------------------------


class WeaknessStore:
    """Async SQLite store that tracks recurring error patterns per session.

    All public methods are ``async`` and open a connection for the duration
    of a single operation, making the class safe in any async context without
    explicit connection lifecycle management.

    Args:
        db_path: Absolute path to the SQLite database file.
                 Shares the same file as :class:`~app.memory.session_memory.SessionMemory`
                 (defaults to :data:`app.config.SQLITE_DB_PATH`).
    """

    def __init__(self, db_path: str = SQLITE_DB_PATH) -> None:
        self.db_path: str = db_path

    # ── Schema ──────────────────────────────────────────────────────────────

    async def init_db(self) -> None:
        """Create the ``weaknesses`` table and its index if absent.

        Idempotent — safe to call on every application start.

        Raises:
            aiosqlite.Error: On unexpected SQLite errors.
        """
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS weaknesses (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id  TEXT    NOT NULL,
                    error_type  TEXT    NOT NULL,
                    language    TEXT    NOT NULL DEFAULT 'unknown',
                    frequency   INTEGER NOT NULL DEFAULT 1,
                    first_seen  TEXT    NOT NULL,
                    last_seen   TEXT    NOT NULL,
                    UNIQUE (session_id, error_type)
                )
            """)
            await db.execute("""
                CREATE INDEX IF NOT EXISTS idx_weaknesses_session
                ON weaknesses (session_id, frequency DESC)
            """)
            await db.commit()

        logger.info(
            "WeaknessStore.init_db: 'weaknesses' table ready at %s.", self.db_path
        )

    # ── Write ────────────────────────────────────────────────────────────────

    async def record_error(
        self,
        session_id: str,
        error_type: str,
        language: str,
    ) -> None:
        """Upsert an error occurrence for a session.

        If ``(session_id, error_type)`` already exists the ``frequency``
        counter is incremented and ``last_seen`` is updated.  Otherwise a
        new row is inserted with ``frequency = 1``.

        Args:
            session_id: UUID of the user session.
            error_type: Python/JS/Java/C++ error class name (e.g. ``"IndexError"``).
            language:   Canonical language name (e.g. ``"python"``).

        Raises:
            aiosqlite.Error: On unexpected SQLite errors.
        """
        now: str = datetime.now(timezone.utc).isoformat()

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO weaknesses
                    (session_id, error_type, language, frequency, first_seen, last_seen)
                VALUES (?, ?, ?, 1, ?, ?)
                ON CONFLICT(session_id, error_type) DO UPDATE SET
                    frequency = frequency + 1,
                    last_seen = excluded.last_seen
                """,
                (session_id, error_type, language, now, now),
            )
            await db.commit()

        logger.debug(
            "WeaknessStore.record_error: session_id=%s  error_type=%s  language=%s",
            session_id, error_type, language,
        )

    # ── Read ─────────────────────────────────────────────────────────────────

    async def get_weaknesses(self, session_id: str) -> list[dict[str, Any]]:
        """Return all weakness records for a session, ordered by frequency.

        Args:
            session_id: UUID of the session to query.

        Returns:
            List of dicts (all table columns), sorted descending by
            ``frequency``.  Empty list if no records exist.

        Raises:
            aiosqlite.Error: On unexpected SQLite errors.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT
                    id, session_id, error_type, language,
                    frequency, first_seen, last_seen
                FROM weaknesses
                WHERE session_id = ?
                ORDER BY frequency DESC
                """,
                (session_id,),
            )
            rows = await cursor.fetchall()

        records = [dict(row) for row in rows]
        logger.debug(
            "WeaknessStore.get_weaknesses: session_id=%s  rows=%d",
            session_id, len(records),
        )
        return records

    async def get_top_errors(
        self,
        session_id: str,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Return the *limit* most frequent error types for a session.

        Useful for generating a summary diagnostic report for the student.

        Args:
            session_id: UUID of the session to query.
            limit:      Maximum number of error types to return (default 5).

        Returns:
            List of dicts with keys ``error_type``, ``language``,
            ``frequency``, ``first_seen``, ``last_seen`` — ordered by
            ``frequency`` descending.

        Raises:
            aiosqlite.Error: On unexpected SQLite errors.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT
                    error_type, language, frequency, first_seen, last_seen
                FROM weaknesses
                WHERE session_id = ?
                ORDER BY frequency DESC
                LIMIT ?
                """,
                (session_id, limit),
            )
            rows = await cursor.fetchall()

        records = [dict(row) for row in rows]
        logger.info(
            "WeaknessStore.get_top_errors: session_id=%s  limit=%d  returned=%d",
            session_id, limit, len(records),
        )
        return records

    async def get_global_top_errors(
        self,
        language: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Return the most common error types across ALL sessions.

        Useful for analytics dashboards or pre-seeding new RAG content.

        Args:
            language: Filter by language (e.g. ``"python"``).  ``None``
                      returns errors across all languages.
            limit:    Maximum number of rows to return.

        Returns:
            List of dicts with ``error_type``, ``language``,
            ``total_frequency`` (summed across sessions).
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            if language:
                cursor = await db.execute(
                    """
                    SELECT
                        error_type,
                        language,
                        SUM(frequency) AS total_frequency
                    FROM weaknesses
                    WHERE language = ?
                    GROUP BY error_type, language
                    ORDER BY total_frequency DESC
                    LIMIT ?
                    """,
                    (language, limit),
                )
            else:
                cursor = await db.execute(
                    """
                    SELECT
                        error_type,
                        language,
                        SUM(frequency) AS total_frequency
                    FROM weaknesses
                    GROUP BY error_type, language
                    ORDER BY total_frequency DESC
                    LIMIT ?
                    """,
                    (limit,),
                )
            rows = await cursor.fetchall()

        return [dict(row) for row in rows]

    async def delete_session_weaknesses(self, session_id: str) -> int:
        """Delete all weakness records for *session_id*.

        Intended for GDPR-style data erasure or test teardown.

        Args:
            session_id: UUID of the session whose records should be removed.

        Returns:
            Number of rows deleted.

        Raises:
            aiosqlite.Error: On unexpected SQLite errors.
        """
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "DELETE FROM weaknesses WHERE session_id = ?",
                (session_id,),
            )
            deleted: int = cursor.rowcount
            await db.commit()

        logger.info(
            "WeaknessStore.delete_session_weaknesses: session_id=%s  deleted=%d",
            session_id, deleted,
        )
        return deleted


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_weakness_store: WeaknessStore | None = None


def get_weakness_store() -> WeaknessStore:
    """Return the module-level :class:`WeaknessStore` singleton.

    Returns:
        Shared :class:`WeaknessStore` instance.
    """
    global _weakness_store
    if _weakness_store is None:
        _weakness_store = WeaknessStore()
    return _weakness_store
