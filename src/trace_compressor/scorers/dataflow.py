"""Causal data-flow scorer linking tool outputs to downstream tool arguments."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np

from ..context import TraceContext
from .base import BaseScorer, register_scorer

_TOKEN_SPLIT_RE = re.compile(
    r"[\s()\[\]{}\"',;:=<>|，。！？；：、（）【】《》「」『』“”‘’]+"
)
_CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LINE_SUFFIX_RE = re.compile(r":\d+$")
_NOISE_TOKENS = frozenset(
    {
        "true",
        "false",
        "none",
        "null",
        "error",
        "status",
        "result",
        "output",
        "success",
        "failed",
        "line",
        "lines",
        "file",
        "files",
        "path",
        "code",
        "text",
        "data",
        "type",
        "name",
        "value",
        "info",
        "index",
        "items",
        "count",
        "found",
        "match",
        "matches",
    }
)


def _extract_tokens_from_string(text: str, min_token_len: int) -> set[str]:
    tokens: set[str] = set()
    cjk_min_len = max(2, min_token_len // 2)
    for raw_part in _TOKEN_SPLIT_RE.split(text):
        part = _LINE_SUFFIX_RE.sub(
            "", raw_part.strip("`\"'.,!?，。！？；：、（）【】《》「」『』“”‘’")
        )
        if not part:
            continue
        low = part.lower()
        effective_min = cjk_min_len if _CJK_CHAR_RE.search(low) else min_token_len
        if len(low) >= effective_min and low not in _NOISE_TOKENS:
            tokens.add(low)

        # Also extract path basename and file stem so full paths link to filenames
        if "/" in low or "\\" in low:
            normalized_path = low.replace("\\", "/")
            basename = normalized_path.rsplit("/", 1)[-1]
            if len(basename) >= min_token_len and basename not in _NOISE_TOKENS:
                tokens.add(basename)
            if "." in basename:
                stem = basename.rsplit(".", 1)[0]
                if len(stem) >= min_token_len and stem not in _NOISE_TOKENS:
                    tokens.add(stem)
    return tokens


def _extract_value_tokens(value: Any, min_token_len: int) -> set[str]:
    if value is None or isinstance(value, bool):
        return set()
    if isinstance(value, (int, float)):
        s = str(value)
        return {s} if len(s) >= min_token_len else set()
    if isinstance(value, str):
        return _extract_tokens_from_string(value, min_token_len)
    if isinstance(value, dict):
        out: set[str] = set()
        for val in value.values():
            out.update(_extract_value_tokens(val, min_token_len))
        return out
    if isinstance(value, (list, tuple, set)):
        out = set()
        for item in value:
            out.update(_extract_value_tokens(item, min_token_len))
        return out
    return _extract_tokens_from_string(str(value), min_token_len)


def _is_specific_identifier(token: str) -> bool:
    return any(ch in token for ch in ("/", ".", "_")) or any(ch.isdigit() for ch in token)


@register_scorer
class DataFlowScorer(BaseScorer):
    """Scores steps whose ``tool_output`` values are consumed by later ``tool_args``.

    Identifies causally influential tool calls (discovered paths, IDs, symbols) while
    suppressing dead-end calls whose outputs are never referenced downstream.
    """

    name = "data_flow"
    supported_kinds = frozenset({"tool_call", "tool_result"})

    def __init__(
        self,
        min_token_len: int = 4,
        distance_decay: float = 0.95,
    ) -> None:
        if min_token_len < 1:
            raise ValueError(f"min_token_len must be >= 1, got {min_token_len}")
        if not 0.0 < distance_decay <= 1.0:
            raise ValueError(f"distance_decay must be in (0, 1], got {distance_decay}")

        self.min_token_len = int(min_token_len)
        self.distance_decay = float(distance_decay)

    def _cache_key(self) -> str:
        return f"dataflow_tokens::min={self.min_token_len}"

    def score(self, ctx: TraceContext) -> np.ndarray:
        """Compute causal downstream data-flow scores for each step."""
        n = ctx.num_steps
        if n == 0:
            return np.empty(0, dtype=np.float64)

        extracted: tuple[list[set[str]], list[set[str]]] = ctx.get_or_compute(
            self._cache_key(),
            lambda: (
                [
                    _extract_value_tokens(step.tool_output, self.min_token_len)
                    if step.kind != "thought" and step.tool_output is not None
                    else set()
                    for step in ctx.steps
                ],
                [
                    _extract_value_tokens(step.tool_args, self.min_token_len)
                    if step.kind != "thought" and step.tool_args is not None
                    else set()
                    for step in ctx.steps
                ],
            ),
        )
        output_tokens, arg_tokens = extracted

        doc_freq: Counter[str] = Counter()
        for out_set, arg_set in zip(output_tokens, arg_tokens, strict=True):
            for tok in out_set | arg_set:
                doc_freq[tok] += 1

        token_weights: dict[str, float] = {}
        for tok, df in doc_freq.items():
            idf = math.log((n + 1.0) / (df + 1.0)) + 0.5
            boost = 1.5 if _is_specific_identifier(tok) else 1.0
            token_weights[tok] = idf * boost

        scores = np.zeros(n, dtype=np.float64)
        for i in range(n):
            out_i = output_tokens[i]
            if not out_i:
                continue
            total_influence = 0.0
            for j in range(i + 1, n):
                arg_j = arg_tokens[j]
                if not arg_j:
                    continue
                overlap = out_i & arg_j
                if not overlap:
                    continue
                overlap_weight = sum(token_weights.get(tok, 1.0) for tok in overlap)
                decay = self.distance_decay ** (j - i - 1)
                total_influence += math.log1p(overlap_weight) * decay
            scores[i] = total_influence

        return scores

    @classmethod
    def from_config(cls, params: dict[str, Any] | None = None) -> DataFlowScorer:
        return cls(**(params or {}))
