"""Dictionary-free structural and syntactic shift scorer."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..context import TraceContext
from .base import BaseScorer, register_scorer

_WORD_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_CLAUSE_PUNCT_RE = re.compile(r"[,;:—–()]")


@dataclass(frozen=True, slots=True)
class _StepStructuralFeatures:
    token_count: int
    char_count: int
    assertion: float


def _extract_structural_features(texts: list[str]) -> list[_StepStructuralFeatures]:
    features: list[_StepStructuralFeatures] = []
    for raw in texts:
        text = raw.strip()
        tokens = _WORD_TOKEN_RE.findall(text)
        token_count = len(tokens)
        char_count = len(text)

        has_question = 1.0 if "?" in text else 0.0
        has_hesitation = (
            1.0
            if ("..." in text or "…" in text or "?!" in text or "??" in text)
            else 0.0
        )
        clause_count = len(_CLAUSE_PUNCT_RE.findall(text))
        clause_density = float(clause_count) / float(max(token_count, 1))

        if (text.endswith(".") or text.endswith("!")) and not (
            text.endswith("...") or text.endswith("…")
        ) and "?" not in text:
            assertive_ending = 1.0
        elif "?" not in text and not (text.endswith("...") or text.endswith("…")):
            assertive_ending = 0.5
        else:
            assertive_ending = 0.0

        uncertainty = float(
            np.clip(
                0.6 * has_question
                + 0.3 * has_hesitation
                + 0.1 * min(clause_density * 4.0, 1.0),
                0.0,
                1.0,
            )
        )
        assertion = 0.5 * assertive_ending + 0.5 * (1.0 - uncertainty)
        features.append(
            _StepStructuralFeatures(
                token_count=token_count,
                char_count=char_count,
                assertion=float(assertion),
            )
        )
    return features


@register_scorer
class StructuralShiftScorer(BaseScorer):
    """Detects structural transitions from exploratory prose to concise assertions.

    Operates purely on punctuation, clause density, and relative step length
    without any keyword lists or language-specific dictionaries.
    """

    name = "structural_shift"

    def __init__(self, window_size: int = 3, shift_weight: float = 0.6) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        if not 0.0 <= shift_weight <= 1.0:
            raise ValueError(f"shift_weight must be in [0, 1], got {shift_weight}")

        self.window_size = int(window_size)
        self.shift_weight = float(shift_weight)

    def score(self, ctx: TraceContext) -> np.ndarray:
        """Compute structural shift scores for ``thought`` steps; ``0.0`` for tool steps."""
        n = ctx.num_steps
        if n == 0:
            return np.empty(0, dtype=np.float64)

        thought_indices = [
            i
            for i, step in enumerate(ctx.steps)
            if step.kind == "thought" and step.text.strip()
        ]
        if not thought_indices:
            return np.zeros(n, dtype=np.float64)

        thought_texts = [ctx.steps[i].text for i in thought_indices]
        features: list[_StepStructuralFeatures] = ctx.get_or_compute(
            "structural_features::thoughts",
            lambda: _extract_structural_features(thought_texts),
        )

        scores = np.zeros(n, dtype=np.float64)
        if len(thought_indices) == 1:
            scores[thought_indices[0]] = features[0].assertion
            return scores

        assertions = np.array([f.assertion for f in features], dtype=np.float64)
        lengths = np.array([float(f.token_count) for f in features], dtype=np.float64)

        scores[thought_indices[0]] = (1.0 - self.shift_weight) * assertions[0]
        for k in range(1, len(thought_indices)):
            start = max(0, k - self.window_size)
            mean_assertion_prev = float(np.mean(assertions[start:k]))
            mean_len_prev = float(np.mean(lengths[start:k]))

            assertion_jump = max(0.0, float(assertions[k]) - mean_assertion_prev)
            conciseness = float(
                np.clip((mean_len_prev - lengths[k]) / (mean_len_prev + 1.0), 0.0, 1.0)
            )
            shift = 0.6 * assertion_jump + 0.4 * conciseness
            scores[thought_indices[k]] = (
                self.shift_weight * shift
                + (1.0 - self.shift_weight) * float(assertions[k])
            )

        return scores

    @classmethod
    def from_config(cls, params: dict[str, Any] | None = None) -> StructuralShiftScorer:
        return cls(**(params or {}))
