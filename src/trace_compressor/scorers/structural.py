"""Dictionary-free structural and syntactic shift scorer."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np

from ..context import TraceContext
from .base import BaseScorer, register_scorer

_WORD_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_NON_CJK_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9_]+")
_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_CLAUSE_PUNCT_RE = re.compile(r"[,;:—–()，；：、（）]")


def _tokenize_mixed_text(text: str) -> list[str]:
    """Tokenize mixed EN/RU/CJK text using words for alphabetic scripts and CJK bigrams."""
    if not _CJK_CHAR_RE.search(text):
        return _WORD_TOKEN_RE.findall(text)

    tokens = _NON_CJK_WORD_RE.findall(text)
    for run in _CJK_RUN_RE.findall(text):
        if len(run) == 1:
            tokens.append(run)
        else:
            for idx in range(len(run) - 1):
                tokens.append(run[idx : idx + 2])
    return tokens


def _effective_word_count(text: str) -> int:
    """Count word-equivalent units so CJK sentences without spaces aren't treated as 1 word."""
    cjk_chars = len(_CJK_CHAR_RE.findall(text))
    if cjk_chars == 0:
        return len(text.split())
    non_cjk_words = len(_NON_CJK_WORD_RE.findall(text))
    return max(1, non_cjk_words + int(cjk_chars / 2.5))


@dataclass(frozen=True, slots=True)
class _StepStructuralFeatures:
    token_count: int
    word_count: int
    char_count: int
    assertion: float
    is_leadin: bool


def _extract_structural_features(texts: list[str]) -> list[_StepStructuralFeatures]:
    features: list[_StepStructuralFeatures] = []
    for raw in texts:
        text = raw.strip()
        tokens = _tokenize_mixed_text(text)
        token_count = len(tokens)
        word_count = _effective_word_count(text)
        char_count = len(text)
        is_leadin = text.endswith((":", "："))

        has_question = 1.0 if ("?" in text or "？" in text) else 0.0
        has_hesitation = (
            1.0
            if (
                "..." in text
                or "…" in text
                or "……" in text
                or "?!" in text
                or "？！" in text
                or "??" in text
                or "？？" in text
            )
            else 0.0
        )
        clause_count = len(_CLAUSE_PUNCT_RE.findall(text))
        clause_density = float(clause_count) / float(max(token_count, 1))

        if (
            not is_leadin
            and text.endswith((".", "!", "。", "！"))
            and not text.endswith(("...", "…", "……"))
            and "?" not in text
            and "？" not in text
        ):
            assertive_ending = 1.0
        elif (
            not is_leadin
            and "?" not in text
            and "？" not in text
            and not text.endswith(("...", "…", "……"))
        ):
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
                word_count=word_count,
                char_count=char_count,
                assertion=float(assertion),
                is_leadin=is_leadin,
            )
        )
    return features


def _compute_thought_specificity(thought_texts: list[str]) -> np.ndarray:
    """Compute dictionary-free lexical specificity (IDF + entity/identifier density) in [0, 1]."""
    m = len(thought_texts)
    if m == 0:
        return np.empty(0, dtype=np.float64)

    tokenized = [_tokenize_mixed_text(raw.strip()) for raw in thought_texts]
    df: Counter[str] = Counter()
    for tokens in tokenized:
        for tok in {t.lower() for t in tokens}:
            df[tok] += 1

    max_idf = math.log((m + 1.0) / 2.0) if m >= 2 else 1.0
    if max_idf <= 1e-12:
        max_idf = 1.0

    spec = np.zeros(m, dtype=np.float64)
    for k, tokens in enumerate(tokenized):
        if not tokens:
            spec[k] = 0.0
            continue
        idf_sum = sum(math.log((m + 1.0) / (df[t.lower()] + 1.0)) for t in tokens)
        mean_idf = min(1.0, max(0.0, (idf_sum / float(len(tokens))) / max_idf))
        specific_count = sum(
            1
            for t in tokens
            if len(t) >= 8
            or any(c.isdigit() for c in t)
            or "_" in t
            or any(c.isupper() for c in t[1:])
        )
        entity_density = min(1.0, (float(specific_count) / float(len(tokens))) / 0.35)
        spec[k] = 0.55 * mean_idf + 0.45 * entity_density

    return spec


@register_scorer
class StructuralShiftScorer(BaseScorer):
    """Detects structural transitions from exploratory prose to concise assertions.

    Operates purely on punctuation, clause density, and relative step length
    without any keyword lists or language-specific dictionaries.
    """

    name = "structural_shift"
    supported_kinds = frozenset({"thought"})

    def __init__(
        self,
        window_size: int = 3,
        shift_weight: float = 0.6,
        min_substantive_words: int = 4,
        specificity_weight: float = 0.0,
    ) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        if not 0.0 <= shift_weight <= 1.0:
            raise ValueError(f"shift_weight must be in [0, 1], got {shift_weight}")
        if min_substantive_words < 1:
            raise ValueError(
                f"min_substantive_words must be >= 1, got {min_substantive_words}"
            )
        if not 0.0 <= specificity_weight <= 1.0:
            raise ValueError(
                f"specificity_weight must be in [0, 1], got {specificity_weight}"
            )

        self.window_size = int(window_size)
        self.shift_weight = float(shift_weight)
        self.min_substantive_words = int(min_substantive_words)
        self.specificity_weight = float(specificity_weight)

    def _apply_filler_damping(self, raw: float, feat: _StepStructuralFeatures) -> float:
        score = raw
        if feat.word_count < self.min_substantive_words:
            scale = (float(feat.word_count) / float(self.min_substantive_words)) ** 1.5
            score *= scale
        if feat.is_leadin:
            score *= 0.25
        return score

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
            "structural_features::thoughts_v2",
            lambda: _extract_structural_features(thought_texts),
        )

        scores = np.zeros(n, dtype=np.float64)
        if len(thought_indices) == 1:
            scores[thought_indices[0]] = self._apply_filler_damping(
                features[0].assertion, features[0]
            )
        else:
            assertions = np.array([f.assertion for f in features], dtype=np.float64)
            lengths = np.array([float(f.token_count) for f in features], dtype=np.float64)

            raw0 = (1.0 - self.shift_weight) * assertions[0]
            scores[thought_indices[0]] = self._apply_filler_damping(raw0, features[0])
            for k in range(1, len(thought_indices)):
                feat = features[k]
                start = max(0, k - self.window_size)
                mean_assertion_prev = float(np.mean(assertions[start:k]))
                mean_len_prev = float(np.mean(lengths[start:k]))

                assertion_jump = max(0.0, float(assertions[k]) - mean_assertion_prev)
                if feat.word_count < self.min_substantive_words:
                    conciseness = 0.0
                else:
                    conciseness = float(
                        np.clip(
                            (mean_len_prev - lengths[k]) / (mean_len_prev + 1.0),
                            0.0,
                            1.0,
                        )
                    )
                shift = 0.6 * assertion_jump + 0.4 * conciseness
                raw_score = (
                    self.shift_weight * shift
                    + (1.0 - self.shift_weight) * float(assertions[k])
                )
                scores[thought_indices[k]] = self._apply_filler_damping(raw_score, feat)

        if self.specificity_weight > 0.0:
            spec: np.ndarray = ctx.get_or_compute(
                "structural_specificity::thoughts_v1",
                lambda: _compute_thought_specificity(thought_texts),
            )
            for k, orig_idx in enumerate(thought_indices):
                scale_k = (1.0 - self.specificity_weight) + self.specificity_weight * float(
                    spec[k]
                )
                scores[orig_idx] *= scale_k

        return scores

    @classmethod
    def from_config(cls, params: dict[str, Any] | None = None) -> StructuralShiftScorer:
        return cls(**(params or {}))
