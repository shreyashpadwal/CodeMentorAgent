"""
vector_store.py — FAISS-backed vector store and RAG agent for Code Mentor Agent.

Architecture
------------
FAISS stores float32 embeddings indexed by position (0, 1, 2, …).
Because FAISS has no native metadata storage, a parallel Python list
``_metadata`` mirrors the index: ``_metadata[i]`` is the dict for the
embedding at FAISS position *i*.

Both artefacts are persisted to ``FAISS_INDEX_PATH``:
  • ``index.faiss``    — binary FAISS index (via ``faiss.write_index``)
  • ``metadata.json``  — JSON-serialised metadata list

A module-level lazy singleton (:func:`get_vector_store`) ensures the index
is loaded from disk exactly once per process start.

LangGraph integration
---------------------
:func:`rag_node` is registered as a node in the state graph.  It builds a
search query from ``state["error_message"]`` and ``state["diagnosis"]``,
retrieves the top-3 similar error/fix pairs, formats them into a readable
string, and returns ``{"rag_context": <formatted_string>}``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from app.config import FAISS_INDEX_PATH
from app.rag.embeddings import EMBEDDING_DIM, get_embedding, get_embeddings_batch
from app.state import MentorState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_INDEX_DIR = Path(FAISS_INDEX_PATH)
_INDEX_FILE = _INDEX_DIR / "index.faiss"
_META_FILE = _INDEX_DIR / "metadata.json"


# ---------------------------------------------------------------------------
# FAISSVectorStore
# ---------------------------------------------------------------------------


class FAISSVectorStore:
    """FAISS-based vector store for error/fix code pairs.

    Stores embedding vectors in a ``faiss.IndexFlatIP`` (inner-product,
    equivalent to cosine similarity when vectors are L2-normalised) and keeps
    metadata in a parallel Python list.

    Attributes:
        _index:    The live FAISS index object.
        _metadata: Parallel list of metadata dicts; ``_metadata[i]``
                   corresponds to vector at FAISS position *i*.
    """

    def __init__(self) -> None:
        """Initialise the store.

        Attempts to load a persisted index from ``FAISS_INDEX_PATH``.
        Falls back to creating a fresh empty index if no saved index is found.
        """
        self._index: faiss.IndexFlatIP
        self._metadata: list[dict[str, Any]] = []

        if _INDEX_FILE.exists() and _META_FILE.exists():
            try:
                self.load()
                logger.info(
                    "FAISSVectorStore: loaded existing index (%d vectors) from %s.",
                    self._index.ntotal, _INDEX_FILE,
                )
                return
            except Exception as exc:
                logger.warning(
                    "FAISSVectorStore: could not load saved index (%s) — creating new one.",
                    exc,
                )

        self._index = faiss.IndexFlatIP(EMBEDDING_DIM)
        self._metadata = []
        logger.info(
            "FAISSVectorStore: created new empty IndexFlatIP (dim=%d).", EMBEDDING_DIM
        )

    # ── Write operations ───────────────────────────────────────────────────

    def add_error_fix_pair(
        self,
        error_message: str,
        fixed_code: str,
        metadata: dict[str, Any],
    ) -> None:
        """Embed *error_message* and add it to the FAISS index.

        The embedding is computed from the error message text (which is what
        the RAG agent will later search against).  Full metadata — including
        the fixed code and any extra fields — is stored in the parallel list.

        Args:
            error_message: Raw error string (e.g. traceback).
            fixed_code:    The corrected source code.
            metadata:      Dict with keys such as ``"error_type"``,
                           ``"language"``, ``"buggy_code"``, ``"explanation"``.
                           ``"error_message"`` and ``"fixed_code"`` are
                           injected automatically.
        """
        vector: np.ndarray = get_embedding(error_message).reshape(1, -1)

        self._index.add(vector)  # type: ignore[arg-type]

        entry: dict[str, Any] = {
            **metadata,
            "error_message": error_message,
            "fixed_code": fixed_code,
        }
        self._metadata.append(entry)

        logger.debug(
            "FAISSVectorStore.add: total=%d  error_type=%s",
            self._index.ntotal, metadata.get("error_type", "?"),
        )

    def add_batch(self, entries: list[dict[str, Any]]) -> None:
        """Add multiple error/fix pairs in a single embedding pass.

        More efficient than calling :meth:`add_error_fix_pair` in a loop
        because the sentence-transformer encodes all texts together.

        Args:
            entries: List of dicts, each with at minimum:
                     ``error_message``, ``fixed_code``, and any extra
                     metadata fields (``error_type``, ``language``, …).
        """
        if not entries:
            return

        texts = [e["error_message"] for e in entries]
        vectors: np.ndarray = get_embeddings_batch(texts)   # (N, 384)

        self._index.add(vectors)  # type: ignore[arg-type]

        for entry in entries:
            self._metadata.append({**entry})

        logger.info(
            "FAISSVectorStore.add_batch: added %d entries — total=%d.",
            len(entries), self._index.ntotal,
        )

    # ── Read operations ────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Find the *top_k* most similar error/fix pairs for *query*.

        Args:
            query:  Free-text search string (typically the error message or a
                    combined error+diagnosis string).
            top_k:  Number of results to return.  Capped at the index size.

        Returns:
            List of metadata dicts ordered by descending similarity.
            Each dict has all fields from :meth:`add_error_fix_pair` plus
            a ``"score"`` key (cosine similarity ∈ [−1, 1]).
            Returns ``[]`` when the index is empty.
        """
        if self._index.ntotal == 0:
            logger.debug("FAISSVectorStore.search: index is empty — returning [].")
            return []

        effective_k = min(top_k, self._index.ntotal)
        query_vec: np.ndarray = get_embedding(query).reshape(1, -1)

        distances: np.ndarray
        indices: np.ndarray
        distances, indices = self._index.search(query_vec, effective_k)  # type: ignore[arg-type]

        results: list[dict[str, Any]] = []
        for score, idx in zip(distances[0], indices[0]):
            if idx < 0:          # FAISS returns -1 when fewer results exist
                continue
            entry = {**self._metadata[int(idx)], "score": float(score)}
            results.append(entry)

        logger.debug(
            "FAISSVectorStore.search: query_len=%d  top_k=%d  returned=%d",
            len(query), top_k, len(results),
        )
        return results

    # ── Persistence ────────────────────────────────────────────────────────

    def save(self) -> None:
        """Persist the FAISS index and metadata list to disk.

        Creates ``FAISS_INDEX_PATH`` if it does not already exist.

        Raises:
            IOError: If writing either file fails.
        """
        _INDEX_DIR.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._index, str(_INDEX_FILE))

        with _META_FILE.open("w", encoding="utf-8") as fp:
            json.dump(self._metadata, fp, ensure_ascii=False, indent=2)

        logger.info(
            "FAISSVectorStore.save: saved %d vectors → %s",
            self._index.ntotal, _INDEX_DIR,
        )

    def load(self) -> None:
        """Load the FAISS index and metadata list from disk.

        Raises:
            FileNotFoundError: If either the index or metadata file is missing.
            json.JSONDecodeError: If the metadata file is corrupt.
        """
        if not _INDEX_FILE.exists():
            raise FileNotFoundError(f"FAISS index file not found: {_INDEX_FILE}")
        if not _META_FILE.exists():
            raise FileNotFoundError(f"Metadata file not found: {_META_FILE}")

        self._index = faiss.read_index(str(_INDEX_FILE))

        with _META_FILE.open("r", encoding="utf-8") as fp:
            self._metadata = json.load(fp)

        if len(self._metadata) != self._index.ntotal:
            raise ValueError(
                f"Metadata length ({len(self._metadata)}) does not match "
                f"FAISS index size ({self._index.ntotal}).  Index may be corrupt."
            )

        logger.info(
            "FAISSVectorStore.load: loaded %d vectors from %s.",
            self._index.ntotal, _INDEX_DIR,
        )

    @property
    def size(self) -> int:
        """Number of vectors currently stored in the index."""
        return self._index.ntotal


# ---------------------------------------------------------------------------
# Module-level lazy singleton
# ---------------------------------------------------------------------------

_store_instance: FAISSVectorStore | None = None


def get_vector_store() -> FAISSVectorStore:
    """Return the module-level :class:`FAISSVectorStore` singleton.

    Constructs the instance on the first call and returns the cached object
    on all subsequent calls.

    Returns:
        The shared :class:`FAISSVectorStore` instance.
    """
    global _store_instance
    if _store_instance is None:
        _store_instance = FAISSVectorStore()
    return _store_instance


# ---------------------------------------------------------------------------
# Formatting helper
# ---------------------------------------------------------------------------


def _format_rag_results(results: list[dict[str, Any]]) -> str:
    """Format a list of search results as a human-readable string.

    The formatted string is passed directly to the Patcher agent as context.

    Args:
        results: List of metadata dicts returned by :meth:`FAISSVectorStore.search`.

    Returns:
        Multi-line string with one section per result, or an empty string
        when *results* is empty.
    """
    if not results:
        return ""

    sections: list[str] = []
    for i, r in enumerate(results, start=1):
        score_pct = int(r.get("score", 0.0) * 100)
        section = (
            f"=== Similar Error/Fix #{i} "
            f"(similarity: {score_pct}%) ===\n"
            f"Language:   {r.get('language', 'unknown')} | "
            f"Error Type: {r.get('error_type', 'Unknown')}\n\n"
            f"Error Message:\n{r.get('error_message', '')}\n\n"
            f"Buggy Code:\n{r.get('buggy_code', '')}\n\n"
            f"Fixed Code:\n{r.get('fixed_code', '')}\n\n"
            f"Explanation:\n{r.get('explanation', '')}"
        )
        sections.append(section)

    return "\n\n" + ("\n\n" + "─" * 60 + "\n\n").join(sections) + "\n"


# ---------------------------------------------------------------------------
# LangGraph node
# ---------------------------------------------------------------------------


async def rag_node(state: MentorState) -> dict[str, Any]:
    """LangGraph node — retrieve similar error/fix pairs from FAISS.

    Builds a combined query string from the raw error message and the
    structured diagnosis (error type + root cause) to improve retrieval
    relevance.  Returns an empty context string when the store has no
    entries or retrieval fails — the Patcher still functions, just without
    prior-fix examples.

    Args:
        state: Current :class:`~app.state.MentorState` snapshot.

    Returns:
        Partial state update::

            {"rag_context": "<formatted multi-section string, or ''>"}
    """
    error_message: str = state.get("error_message", "").strip()
    diagnosis: dict[str, Any] = state.get("diagnosis", {})

    # Build an enriched query: error text + type + root cause
    query_parts: list[str] = []
    if error_message:
        query_parts.append(error_message[:600])
    if diagnosis.get("error_type"):
        query_parts.append(f"Error type: {diagnosis['error_type']}")
    if diagnosis.get("root_cause"):
        query_parts.append(f"Root cause: {diagnosis['root_cause'][:300]}")

    if not query_parts:
        logger.info("rag_node: no error or diagnosis to query — returning empty context.")
        return {"rag_context": ""}

    query = "\n".join(query_parts)

    try:
        store = get_vector_store()
        results = store.search(query, top_k=3)
        rag_context = _format_rag_results(results)

        logger.info(
            "rag_node: retrieved %d results from FAISS (store size=%d).",
            len(results), store.size,
        )

    except Exception as exc:
        logger.error("rag_node: retrieval failed (%s) — returning empty context.", exc)
        rag_context = ""

    return {"rag_context": rag_context}
