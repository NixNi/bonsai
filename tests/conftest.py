"""Shared test fixtures and deterministic mocks for embedders and NLI predictors."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest


class MockEmbedder:
    """Deterministic embedder mapping step prefixes/tags to orthogonal semantic clusters."""

    def __init__(self, cache_key: str = "mock::embeddings") -> None:
        self._cache_key = cache_key
        self.call_count = 0
        self.last_texts: list[str] = []

    @property
    def cache_key(self) -> str:
        return self._cache_key

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        self.call_count += 1
        self.last_texts = list(texts)
        if not self.last_texts:
            return np.empty((0, 0), dtype=np.float32)

        vectors: list[np.ndarray] = []
        for idx, text in enumerate(self.last_texts):
            low = text.lower()
            if "[topic_a]" in low:
                vec = np.array(
                    [1.0, 0.05 * (idx % 3), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    dtype=np.float32,
                )
            elif "[topic_b]" in low:
                vec = np.array(
                    [0.0, 1.0, 0.05 * (idx % 3), 0.0, 0.0, 0.0, 0.0, 0.0],
                    dtype=np.float32,
                )
            elif "[topic_c]" in low:
                vec = np.array(
                    [0.0, 0.0, 1.0, 0.05 * (idx % 3), 0.0, 0.0, 0.0, 0.0],
                    dtype=np.float32,
                )
            elif "[hub]" in low:
                vec = np.array([0.7, 0.7, 0.7, 0.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            else:
                # Deterministic pseudo-semantic vector based on character trigram hashes
                vec = np.zeros(8, dtype=np.float32)
                for pos in range(max(1, len(low) - 2)):
                    chunk = low[pos : pos + 3]
                    bucket = sum(ord(c) for c in chunk) % 8
                    vec[bucket] += 1.0
            norm = float(np.linalg.norm(vec))
            vectors.append(vec / norm if norm > 0 else vec)
        return np.vstack(vectors)


class MockNLIPredictor:
    """Deterministic NLI predictor returning preset or tag-based entailment scores."""

    def __init__(
        self,
        scores_by_substring: dict[str, float] | None = None,
        cache_key: str = "mock::nli",
    ) -> None:
        self.scores_by_substring = scores_by_substring or {}
        self._cache_key = cache_key
        self.call_count = 0
        self.last_hypotheses: list[str] = []

    @property
    def cache_key(self) -> str:
        return self._cache_key

    def entailment_scores(
        self,
        premises: Sequence[str],
        hypotheses: Sequence[str],
    ) -> np.ndarray:
        self.call_count += 1
        self.last_hypotheses = list(hypotheses)
        out = np.zeros(len(premises), dtype=np.float64)
        for i, premise in enumerate(premises):
            score = 0.15
            for substr, val in self.scores_by_substring.items():
                if substr in premise:
                    score = max(score, float(val))
            out[i] = score
        return out


@pytest.fixture
def mock_embedder() -> MockEmbedder:
    return MockEmbedder()


@pytest.fixture
def mock_nli_predictor() -> MockNLIPredictor:
    return MockNLIPredictor(
        scores_by_substring={"[DECISION]": 0.92, "[PIVOT]": 0.85}
    )
