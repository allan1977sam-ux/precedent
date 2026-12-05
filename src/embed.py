"""Lazy fastembed wrapper, BLOB serialization, and cosine similarity."""

from __future__ import annotations

import numpy as np

from src import config

_EMBEDDER = None


def get_embedder():
    """Lazily instantiate and cache the fastembed TextEmbedding model."""
    global _EMBEDDER
    if _EMBEDDER is None:
        from fastembed import TextEmbedding

        _EMBEDDER = TextEmbedding(
            model_name=config.EMBED_MODEL_NAME,
            cache_dir=config.EMBED_CACHE_DIR,
        )
    return _EMBEDDER


def embed_texts(texts: list[str]) -> list[np.ndarray]:
    """Embed a list of texts into float32 numpy vectors."""
    if not texts:
        return []
    embedder = get_embedder()
    return [np.asarray(vec, dtype=np.float32) for vec in embedder.embed(texts)]


def embed_text(text: str) -> np.ndarray:
    """Embed a single text string into a float32 numpy vector."""
    return embed_texts([text])[0]


def to_blob(vec: np.ndarray) -> bytes:
    """Serialize a vector into compact float32 bytes for SQLite BLOB storage."""
    return np.asarray(vec, dtype=np.float32).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    """Deserialize a float32 numpy vector from SQLite BLOB bytes."""
    return np.frombuffer(blob, dtype=np.float32).copy()


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors, returning 0.0 if either is zero-norm."""
    vec_a = np.asarray(a, dtype=np.float32)
    vec_b = np.asarray(b, dtype=np.float32)
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
