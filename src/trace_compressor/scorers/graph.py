"""Graph centrality (LexRank / TextRank) scorer over shared step embeddings."""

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


@register_scorer
class GraphCentralityScorer(BaseScorer):
    """Computes LexRank/TextRank centrality on the step semantic similarity graph.

    Steps that synthesize or connect multiple parts of the reasoning trace receive
    higher centrality scores. Reuses step embeddings cached in ``TraceContext``.
    """

    name = "graph_centrality"

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        similarity_threshold: float = 0.2,
        damping: float = 0.85,
        max_iter: int = 100,
        tol: float = 1e-6,
        continuous: bool = True,
        device: str | None = None,
        batch_size: int = 32,
        text_prefix: str = "",
        embedder: EmbedderProtocol | None = None,
        embedding_cache_key: str | None = None,
        backward_bias: float = 1.0,
        local_files_only: bool | None = None,
        models_dir: str | Path | None = None,
        cache_folder: str | None = None,
    ) -> None:
        if not 0.0 < damping < 1.0:
            raise ValueError(f"damping must be in (0, 1), got {damping}")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}")
        if backward_bias <= 0.0:
            raise ValueError(f"backward_bias must be > 0, got {backward_bias}")

        self.model_name = model_name
        self.similarity_threshold = float(similarity_threshold)
        self.damping = float(damping)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.continuous = bool(continuous)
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
        self.backward_bias = float(backward_bias)

    @property
    def embedding_cache_key(self) -> str:
        """Cache key shared with SemanticBoundaryScorer when using the same embedder."""
        return self._embedding_cache_key or self.embedder.cache_key

    def score(self, ctx: TraceContext) -> np.ndarray:
        """Run LexRank power iteration on the step similarity graph."""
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

        sim = np.clip(embeddings @ embeddings.T, 0.0, 1.0)
        np.fill_diagonal(sim, 0.0)

        if self.continuous:
            adj = np.where(sim >= self.similarity_threshold, sim, 0.0)
        else:
            adj = np.where(sim >= self.similarity_threshold, 1.0, 0.0)

        if np.all(adj <= 1e-12):
            adj = sim.copy()

        if self.backward_bias != 1.0:
            upper_mask = np.triu(np.ones((n, n), dtype=bool), k=1)
            adj = adj.copy()
            adj[upper_mask] *= self.backward_bias

        row_sums = adj.sum(axis=1, keepdims=True)
        transition = np.empty_like(adj, dtype=np.float64)
        uniform_row = 1.0 / float(n)
        non_dangling = (row_sums[:, 0] > 1e-12)
        transition[non_dangling] = adj[non_dangling] / row_sums[non_dangling]
        transition[~non_dangling] = uniform_row

        ranks = np.full(n, uniform_row, dtype=np.float64)
        teleport = (1.0 - self.damping) * uniform_row
        for _ in range(self.max_iter):
            next_ranks = teleport + self.damping * (transition.T @ ranks)
            if float(np.sum(np.abs(next_ranks - ranks))) < self.tol:
                ranks = next_ranks
                break
            ranks = next_ranks

        return ranks

    @classmethod
    def from_config(cls, params: dict[str, Any] | None = None) -> GraphCentralityScorer:
        return cls(**(params or {}))
