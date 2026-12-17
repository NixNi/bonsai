"""Information-gain / novelty scorer over tool execution outputs."""

from __future__ import annotations

from collections import Counter
import math
from typing import Any

import numpy as np

from ..context import TraceContext
from .base import BaseScorer, register_scorer
from .dataflow import _extract_value_tokens, _is_specific_identifier
from .phase import is_passive_tool_step


@register_scorer
class OutputNoveltyScorer(BaseScorer):
    """Scores tool steps by how many novel, high-IDF tokens their output introduces.

    Complements :class:`DataFlowScorer` by highlighting terminal reads/diffs/inspections
    whose outputs bring new evidence into context even without downstream tool arguments.
    """

    name = "output_novelty"
    supported_kinds = frozenset({"tool_call", "tool_result"})

    def __init__(
        self,
        min_token_len: int = 4,
        passive_step_weight: float = 0.20,
        error_output_weight: float = 0.25,
    ) -> None:
        if min_token_len < 1:
            raise ValueError(f"min_token_len must be >= 1, got {min_token_len}")
        if not 0.0 <= passive_step_weight <= 1.0:
            raise ValueError(
                f"passive_step_weight must be in [0, 1], got {passive_step_weight}"
            )
        if not 0.0 <= error_output_weight <= 1.0:
            raise ValueError(
                f"error_output_weight must be in [0, 1], got {error_output_weight}"
            )

        self.min_token_len = int(min_token_len)
        self.passive_step_weight = float(passive_step_weight)
        self.error_output_weight = float(error_output_weight)

    def _cache_key(self) -> str:
        return f"dataflow_tokens::min={self.min_token_len}"

    def score(self, ctx: TraceContext) -> np.ndarray:
        """Compute cumulative novel-output information gain for each tool step."""
        n = ctx.num_steps
        if n == 0:
            return np.empty(0, dtype=np.float64)

        steps = ctx.steps
        extracted: tuple[list[set[str]], list[set[str]]] = ctx.get_or_compute(
            self._cache_key(),
            lambda: (
                [
                    _extract_value_tokens(step.tool_output, self.min_token_len)
                    if step.kind != "thought" and step.tool_output is not None
                    else set()
                    for step in steps
                ],
                [
                    _extract_value_tokens(step.tool_args, self.min_token_len)
                    if step.kind != "thought" and step.tool_args is not None
                    else set()
                    for step in steps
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
        seen_tokens: set[str] = set()

        for i, step in enumerate(steps):
            if step.kind == "thought":
                continue

            out_i = output_tokens[i]
            arg_i = arg_tokens[i]
            if out_i:
                novel = out_i - seen_tokens - arg_i
                if novel:
                    novel_weight = sum(token_weights.get(tok, 1.0) for tok in novel)
                    novel_ratio = float(len(novel)) / float(len(out_i))
                    val = math.log1p(novel_weight) * (0.5 + 0.5 * novel_ratio)
                    if is_passive_tool_step(step.tool_name, step.tool_args):
                        val *= self.passive_step_weight
                    if step.status == "error":
                        val *= self.error_output_weight
                    scores[i] = val

            seen_tokens.update(out_i)
            seen_tokens.update(arg_i)

        return scores

    @classmethod
    def from_config(cls, params: dict[str, Any] | None = None) -> OutputNoveltyScorer:
        return cls(**(params or {}))
