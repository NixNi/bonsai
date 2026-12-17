"""Shared sentence embedding backend and process-level model cache."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

DEFAULT_EMBEDDING_MODEL = "cointegrated/rubert-tiny2"

_MODEL_CACHE: dict[tuple[str, str | None], Any] = {}


def l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each row of a 2D array while preserving zero-norm rows."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    normalized = arr / safe_norms
    return np.where(norms > 1e-12, normalized, 0.0)


@runtime_checkable
class EmbedderProtocol(Protocol):
    """Protocol for pluggable sentence embedders (real or mocked in tests)."""

    @property
    def cache_key(self) -> str:
        """Deterministic key identifying embedding space for TraceContext sharing."""
        ...

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode ``texts`` into a 2D NumPy array of shape ``(len(texts), dim)``."""
        ...


class SentenceTransformerEmbedder:
    """Local SentenceTransformer wrapper with lazy loading and process-wide caching."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str | None = None,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        text_prefix: str = "",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.text_prefix = text_prefix

    @property
    def cache_key(self) -> str:
        """Deterministic TraceContext cache key shared across scorers with matching config."""
        return (
            f"embeddings::{self.model_name}::{self.text_prefix}"
            f"::norm={self.normalize_embeddings}"
        )

    def _get_model(self) -> Any:
        key = (self.model_name, self.device)
        if key not in _MODEL_CACHE:
            from sentence_transformers import SentenceTransformer

            _MODEL_CACHE[key] = SentenceTransformer(self.model_name, device=self.device)
        return _MODEL_CACHE[key]

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a sequence of step strings into dense embeddings."""
        items = list(texts)
        if not items:
            return np.empty((0, 0), dtype=np.float32)

        if self.text_prefix:
            items = [f"{self.text_prefix}{text}" for text in items]

        model = self._get_model()
        embeddings = model.encode(
            items,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize_embeddings,
        )
        return np.asarray(embeddings, dtype=np.float32)
