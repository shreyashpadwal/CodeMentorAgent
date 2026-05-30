"""
embeddings.py — Sentence-Transformer embedding utilities for Code Mentor Agent.

Loads the ``all-MiniLM-L6-v2`` model exactly once at module level and exposes
two public functions used by the FAISS vector store:

    get_embedding(text)          → shape (384,)   float32 ndarray
    get_embeddings_batch(texts)  → shape (N, 384) float32 ndarray

The model produces L2-normalised vectors, so cosine similarity is equivalent
to inner-product distance.  The output dimension is always 384.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
EMBEDDING_DIM: int = 384   # fixed output dimension of all-MiniLM-L6-v2

# ---------------------------------------------------------------------------
# Module-level model cache — loaded once, reused on every call.
# ---------------------------------------------------------------------------

logger.info("Loading sentence-transformer model '%s' …", EMBEDDING_MODEL_NAME)
_model: SentenceTransformer = SentenceTransformer(EMBEDDING_MODEL_NAME)
logger.info(
    "Sentence-transformer model loaded. Embedding dimension: %d.", EMBEDDING_DIM
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_embedding(text: str) -> np.ndarray:
    """Embed a single text string and return a 1-D float32 vector.

    The vector is L2-normalised so that inner-product search in FAISS is
    equivalent to cosine similarity.

    Args:
        text: Any non-empty string (error message, code snippet, query …).

    Returns:
        A float32 numpy array of shape ``(384,)``.

    Raises:
        ValueError: If *text* is empty after stripping whitespace.
    """
    if not text or not text.strip():
        raise ValueError("Cannot embed an empty or whitespace-only string.")

    vector: np.ndarray = _model.encode(
        text,
        normalize_embeddings=True,   # cosine-ready
        show_progress_bar=False,
    )
    return vector.astype(np.float32)


def get_embeddings_batch(texts: List[str]) -> np.ndarray:
    """Embed a list of strings and return a 2-D float32 matrix.

    Processes the full list in one forward pass for efficiency.

    Args:
        texts: Non-empty list of strings.  Individual strings may be empty
               but the list itself must contain at least one element.

    Returns:
        A float32 numpy array of shape ``(len(texts), 384)``.

    Raises:
        ValueError: If *texts* is empty.
    """
    if not texts:
        raise ValueError("texts list must contain at least one element.")

    # Replace blank strings with a placeholder so the model never sees ""
    sanitised: List[str] = [t if t.strip() else "<empty>" for t in texts]

    matrix: np.ndarray = _model.encode(
        sanitised,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=64,
    )
    logger.debug(
        "get_embeddings_batch: encoded %d texts → shape %s",
        len(texts), matrix.shape,
    )
    return matrix.astype(np.float32)
