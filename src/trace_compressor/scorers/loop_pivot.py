"""Error-to-pivot and repetitive-loop collapse scorer for agent tool traces."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..context import TraceContext
from ..types import TraceStep
from .base import BaseScorer, register_scorer
from .phase import is_passive_tool_step


def _arg_value_tokens(tool_args: dict[str, Any] | None) -> set[str]:
    if not tool_args:
        return set()
    tokens: set[str] = set()

    def _collect(val: Any) -> None:
        if val is None:
            return
        if isinstance(val, dict):
            for v in val.values():
                _collect(v)
        elif isinstance(val, (list, tuple, set)):
            for item in val:
                _collect(item)
        else:
            for part in str(val).strip().lower().split():
                if part:
                    tokens.add(part)

    _collect(tool_args)
    return tokens


def _jaccard_distance(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return 1.0 - (float(len(a & b)) / float(len(union)))


def _is_paired_tool_result(prev_step: TraceStep | None, curr_step: TraceStep) -> bool:
    return (
        prev_step is not None
        and prev_step.kind == "tool_call"
        and curr_step.kind == "tool_result"
        and prev_step.tool_name is not None
        and curr_step.tool_name == prev_step.tool_name
    )


@register_scorer
class LoopAndPivotScorer(BaseScorer):
    """Detects post-error strategy pivots/recoveries and collapses repetitive loops.

    - **Error pivot / recovery:** Following a ``status == "error"`` step, failing
      retries stay suppressed at ``0.0`` while the first non-error pivot or fixed
      recovery step receives a high score.
    - **Loop collapse:** Consecutive calls to the same tool suppress intermediate
      iterations (score ``0.0``) while elevating the final non-error step of the run.
    """

    name = "loop_and_pivot"
    supported_kinds = frozenset({"tool_call", "tool_result"})

    def __init__(
        self,
        min_loop_len: int = 2,
        arg_change_threshold: float = 0.4,
        pivot_weight: float = 1.0,
        loop_exit_weight: float = 0.75,
        recovery_weight: float = 0.90,
        passive_step_weight: float = 0.20,
    ) -> None:
        if min_loop_len < 2:
            raise ValueError(f"min_loop_len must be >= 2, got {min_loop_len}")
        if not 0.0 <= arg_change_threshold <= 1.0:
            raise ValueError(
                f"arg_change_threshold must be in [0, 1], got {arg_change_threshold}"
            )
        if pivot_weight < 0.0 or loop_exit_weight < 0.0 or recovery_weight < 0.0:
            raise ValueError("weights must be >= 0")
        if not 0.0 <= passive_step_weight <= 1.0:
            raise ValueError(
                f"passive_step_weight must be in [0, 1], got {passive_step_weight}"
            )

        self.min_loop_len = int(min_loop_len)
        self.arg_change_threshold = float(arg_change_threshold)
        self.pivot_weight = float(pivot_weight)
        self.loop_exit_weight = float(loop_exit_weight)
        self.recovery_weight = float(recovery_weight)
        self.passive_step_weight = float(passive_step_weight)

    def score(self, ctx: TraceContext) -> np.ndarray:
        """Compute error-pivot and loop-exit scores across all steps."""
        n = ctx.num_steps
        if n == 0:
            return np.empty(0, dtype=np.float64)

        steps = ctx.steps
        pivot_scores = np.zeros(n, dtype=np.float64)
        loop_scores = np.zeros(n, dtype=np.float64)

        # 1. Error-to-pivot / recovery detection (never reward failing retries)
        pending_err_tool: str | None = None
        pending_err_args: set[str] = set()
        has_pending_error = False

        for i, step in enumerate(steps):
            if step.kind == "thought":
                continue

            if step.status == "error":
                has_pending_error = True
                pending_err_tool = step.tool_name
                pending_err_args = _arg_value_tokens(step.tool_args)
                continue

            if has_pending_error and (step.kind == "tool_call" or step.tool_name):
                if (
                    is_passive_tool_step(step.tool_name, step.tool_args)
                    and self.passive_step_weight < 1.0
                ):
                    continue
                cur_args = _arg_value_tokens(step.tool_args)
                if step.tool_name != pending_err_tool:
                    pivot_scores[i] = self.pivot_weight
                else:
                    dist = _jaccard_distance(cur_args, pending_err_args)
                    if dist >= self.arg_change_threshold:
                        pivot_scores[i] = self.pivot_weight * (0.7 + 0.3 * dist)
                    else:
                        pivot_scores[i] = self.recovery_weight * self.pivot_weight
                has_pending_error = False
                pending_err_tool = None
                pending_err_args = set()

        # 2. Contiguous tool-loop collapse (elevate non-error exit, suppress intermediates)
        run_indices: list[int] = []
        run_tool: str | None = None
        prev_tool_step: TraceStep | None = None

        def _flush_run() -> None:
            if len(run_indices) >= self.min_loop_len:
                exit_idx = run_indices[-1]
                if steps[exit_idx].status != "error":
                    strength = min(1.0, float(len(run_indices)) / 3.0)
                    score = self.loop_exit_weight * strength
                    if is_passive_tool_step(run_tool, steps[exit_idx].tool_args):
                        score *= self.passive_step_weight
                    loop_scores[exit_idx] = score

        for i, step in enumerate(steps):
            if step.kind == "thought" or not step.tool_name:
                continue

            if _is_paired_tool_result(prev_tool_step, step):
                if run_indices:
                    run_indices[-1] = i
                prev_tool_step = step
                continue

            if step.tool_name == run_tool:
                run_indices.append(i)
            else:
                _flush_run()
                run_tool = step.tool_name
                run_indices = [i]
            prev_tool_step = step

        _flush_run()

        return np.maximum(pivot_scores, loop_scores)

    @classmethod
    def from_config(cls, params: dict[str, Any] | None = None) -> LoopAndPivotScorer:
        return cls(**(params or {}))
