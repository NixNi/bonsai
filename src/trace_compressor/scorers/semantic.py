"""Semantic TextTiling boundary scorer based on dense step embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..context import TraceContext
from ..embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EmbedderProtocol,
    SentenceTransformerEmbedder,
    l2_normalize_rows,
)
from .base import BaseScorer, register_scorer


def _text_tiling_depth(similarities: np.ndarray) -> np.ndarray:
    """Compute Hearst TextTiling depth score for each inter-step similarity valley."""
    m = len(similarities)
    depth = np.zeros(m, dtype=np.float64)
    for i in range(m):
        left_peak = similarities[i]
        j = i - 1
        while j >= 0 and similarities[j] >= left_peak:
            left_peak = similarities[j]
            j -= 1

        right_peak = similarities[i]
        j = i + 1
        while j < m and similarities[j] >= right_peak:
            right_peak = similarities[j]
            j += 1

        depth[i] = 0.5 * ((left_peak - similarities[i]) + (right_peak - similarities[i]))
    return np.maximum(depth, 0.0)


@register_scorer
class SemanticBoundaryScorer(BaseScorer):
    """Detects semantic topic shifts using sliding-window TextTiling over embeddings.

    A sharp drop in cosine similarity between the left and right context windows
    elevates the score of the step immediately preceding the boundary.
    """

    name = "semantic_boundary"

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        window_size: int = 2,
        use_depth_score: bool = True,
        depth_weight: float = 0.6,
        device: str | None = None,
        batch_size: int = 32,
        text_prefix: str = "",
        embedder: EmbedderProtocol | None = None,
        embedding_cache_key: str | None = None,
        final_step_novelty_weight: float = 0.0,
        local_files_only: bool | None = None,
        models_dir: str | Path | None = None,
        cache_folder: str | None = None,
    ) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        if not 0.0 <= depth_weight <= 1.0:
            raise ValueError(f"depth_weight must be in [0, 1], got {depth_weight}")
        if not 0.0 <= final_step_novelty_weight <= 1.0:
            raise ValueError(
                "final_step_novelty_weight must be in [0, 1], "
                f"got {final_step_novelty_weight}"
            )

        self.model_name = model_name
        self.window_size = int(window_size)
        self.use_depth_score = bool(use_depth_score)
        self.depth_weight = float(depth_weight)
        self.device = device
        self.batch_size = int(batch_size)
        self.text_prefix = text_prefix
        self.local_files_only = local_files_only
        self.models_dir = str(models_dir) if models_dir is not None else None
        self.cache_folder = str(cache_folder) if cache_folder is not None else None
        self.embedder: EmbedderProtocol = embedder or SentenceTransformerEmbedder(
            model_name=model_name,
            device=device,
            batch_size=batch_size,
            normalize_embeddings=True,
            text_prefix=text_prefix,
            local_files_only=local_files_only,
            models_dir=models_dir,
            cache_folder=cache_folder,
        )
        self._embedding_cache_key = embedding_cache_key
        self.final_step_novelty_weight = float(final_step_novelty_weight)

    @property
    def embedding_cache_key(self) -> str:
        """Cache key used to store/reuse step embeddings in TraceContext."""
        return self._embedding_cache_key or self.embedder.cache_key

    def score(self, ctx: TraceContext) -> np.ndarray:
        """Score each step by the semantic boundary strength immediately after it."""
        n = ctx.num_steps
        if n == 0:
            return np.empty(0, dtype=np.float64)
        if n == 1:
            return np.array([1.0], dtype=np.float64)

        raw_embeddings = ctx.get_or_compute(
            self.embedding_cache_key,
            lambda: self.embedder.encode(ctx.semantic_texts),
        )
        embeddings = l2_normalize_rows(raw_embeddings)
        if embeddings.shape[0] != n:
            raise ValueError(
                f"Embedder returned {embeddings.shape[0]} rows for {n} steps"
            )

        gap_similarities = np.zeros(n - 1, dtype=np.float64)
        w = self.window_size
        for i in range(n - 1):
            left_block = embeddings[max(0, i - w + 1) : i + 1].mean(axis=0)
            right_block = embeddings[i + 1 : min(n, i + 1 + w)].mean(axis=0)

            left_norm = np.linalg.norm(left_block)
            right_norm = np.linalg.norm(right_block)
            if left_norm <= 1e-12 or right_norm <= 1e-12:
                sim = 0.0
            else:
                sim = float(np.dot(left_block / left_norm, right_block / right_norm))
            gap_similarities[i] = float(np.clip(sim, -1.0, 1.0))

        dissimilarity = np.maximum(0.0, 1.0 - gap_similarities)
        if self.use_depth_score and len(gap_similarities) >= 2:
            depth = _text_tiling_depth(gap_similarities)
            gap_scores = self.depth_weight * depth + (1.0 - self.depth_weight) * dissimilarity
        else:
            gap_scores = dissimilarity

        scores = np.zeros(n, dtype=np.float64)
        scores[: n - 1] = gap_scores
        if self.final_step_novelty_weight > 0.0 and n >= 2:
            left_ctx = embeddings[max(0, n - 1 - w) : n - 1].mean(axis=0)
            left_norm = np.linalg.norm(left_ctx)
            if left_norm <= 1e-12:
                last_sim = 0.0
            else:
                last_sim = float(
                    np.clip(
                        np.dot(left_ctx / left_norm, embeddings[n - 1]), -1.0, 1.0
                    )
                )
            base_scale = (
                (1.0 - self.depth_weight)
                if (self.use_depth_score and len(gap_similarities) >= 2)
                else 1.0
            )
            scores[n - 1] = (
                self.final_step_novelty_weight * base_scale * max(0.0, 1.0 - last_sim)
            )
        else:
            scores[n - 1] = 0.0
        return scores

    @classmethod
    def from_config(cls, params: dict[str, Any] | None = None) -> SemanticBoundaryScorer:
        return cls(**(params or {}))
