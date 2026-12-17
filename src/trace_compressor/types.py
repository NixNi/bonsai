"""Strictly typed public data contracts for trace_compressor."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .splitter import split_trace_text

StepKind = Literal["thought", "tool_call", "tool_result"]
StepStatus = Literal["ok", "error"]


def _format_compact_value(value: Any, max_len: int = 120) -> str:
    """Format an arbitrary tool argument or output value into a compact single-line string."""
    if isinstance(value, str):
        compact = " ".join(value.split())
    elif isinstance(value, (int, float, bool)):
        compact = str(value)
    elif isinstance(value, dict):
        items = []
        for k, v in list(value.items())[:5]:
            items.append(f"{k}={_format_compact_value(v, max_len=40)}")
        if len(value) > 5:
            items.append("...")
        compact = "{" + ", ".join(items) + "}"
    elif isinstance(value, (list, tuple, set)):
        seq = list(value)
        items = [_format_compact_value(v, max_len=40) for v in seq[:4]]
        if len(seq) > 4:
            items.append(f"...+{len(seq) - 4}")
        compact = "[" + ", ".join(items) + "]"
    else:
        compact = " ".join(str(value).split())

    if len(compact) > max_len:
        return compact[: max_len - 3] + "..."
    return compact


@dataclass(frozen=True, slots=True)
class TraceStep:
    """Single step in a reasoning, tool-use, or hybrid trace."""

    text: str = ""
    id: str | None = None
    metadata: dict[str, Any] | None = None
    kind: StepKind = "thought"
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    tool_output: Any | None = None
    status: StepStatus | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError(f"TraceStep.text must be str, got {type(self.text).__name__}")
        if self.metadata is not None and not isinstance(self.metadata, dict):
            raise TypeError(
                f"TraceStep.metadata must be dict or None, got {type(self.metadata).__name__}"
            )
        if self.kind not in ("thought", "tool_call", "tool_result"):
            raise ValueError(
                "TraceStep.kind must be 'thought', 'tool_call', or 'tool_result', "
                f"got {self.kind!r}"
            )
        if self.tool_name is not None and not isinstance(self.tool_name, str):
            raise TypeError(
                f"TraceStep.tool_name must be str or None, got {type(self.tool_name).__name__}"
            )
        if self.tool_args is not None and not isinstance(self.tool_args, dict):
            raise TypeError(
                f"TraceStep.tool_args must be dict or None, got {type(self.tool_args).__name__}"
            )
        if self.status is not None and self.status not in ("ok", "error"):
            raise ValueError(
                f"TraceStep.status must be 'ok', 'error', or None, got {self.status!r}"
            )

    def as_semantic_text(self, max_value_len: int = 120) -> str:
        """Return dense-embedder-ready text for both thought and tool steps."""
        if self.kind == "thought":
            return self.text

        parts: list[str] = []
        if self.tool_name:
            parts.append(self.tool_name)

        if self.tool_args:
            arg_bits: list[str] = []
            for key, val in self.tool_args.items():
                if val is None:
                    continue
                formatted = _format_compact_value(val, max_len=max_value_len)
                if formatted:
                    arg_bits.append(f"{key}={formatted}")
            if arg_bits:
                parts.append(" ".join(arg_bits))

        if self.tool_output is not None and (
            self.kind == "tool_result" or not self.tool_args
        ):
            out_str = _format_compact_value(self.tool_output, max_len=max_value_len)
            if out_str:
                parts.append(f"-> {out_str}")

        if self.status == "error":
            parts.append("[error]")

        cleaned_text = self.text.strip()
        if cleaned_text:
            parts.append(cleaned_text)

        return " ".join(parts) if parts else self.kind


@dataclass(slots=True)
class TraceDocument:
    """Ordered collection of reasoning/tool steps with optional document metadata."""

    steps: list[TraceStep] = field(default_factory=list)
    metadata: dict[str, Any] | None = None

    @property
    def texts(self) -> list[str]:
        """Return raw ``step.text`` strings in original order."""
        return [step.text for step in self.steps]

    @property
    def semantic_texts(self) -> list[str]:
        """Return semantic text representations (supporting tool-use steps)."""
        return [step.as_semantic_text() for step in self.steps]

    def __len__(self) -> int:
        return len(self.steps)

    @classmethod
    def from_text(
        cls,
        text: str,
        splitter: Callable[[str], list[str]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TraceDocument:
        """Build a TraceDocument by segmenting raw reasoning text."""
        if not isinstance(text, str):
            raise TypeError(f"Expected str for from_text, got {type(text).__name__}")
        split_fn = splitter or split_trace_text
        raw_steps = split_fn(text)
        steps = [TraceStep(text=s.strip()) for s in raw_steps if s and s.strip()]
        return cls(steps=steps, metadata=metadata)

    @classmethod
    def from_steps(
        cls,
        steps: Sequence[str | TraceStep],
        metadata: dict[str, Any] | None = None,
    ) -> TraceDocument:
        """Build a TraceDocument from pre-split strings or TraceStep instances."""
        normalized: list[TraceStep] = []
        for item in steps:
            if isinstance(item, TraceStep):
                if item.kind != "thought" or item.text.strip():
                    normalized.append(item)
            elif isinstance(item, str):
                cleaned = item.strip()
                if cleaned:
                    normalized.append(TraceStep(text=cleaned))
            else:
                raise TypeError(
                    f"Each step must be str or TraceStep, got {type(item).__name__}"
                )
        return cls(steps=normalized, metadata=metadata)


@dataclass(frozen=True, slots=True)
class DecisionPoint:
    """Key reasoning or tool-use step selected as a decision point."""

    step_index: int
    text: str
    score: float
    module_scores: dict[str, float]
    id: str | None = None
    metadata: dict[str, Any] | None = None
    kind: StepKind = "thought"
    tool_name: str | None = None
    status: StepStatus | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        payload: dict[str, Any] = {
            "step_index": int(self.step_index),
            "text": self.text,
            "score": float(self.score),
            "module_scores": {k: float(v) for k, v in self.module_scores.items()},
            "metadata": self.metadata,
        }
        if self.id is not None:
            payload["id"] = self.id
        if self.kind != "thought":
            payload["kind"] = self.kind
        if self.tool_name is not None:
            payload["tool_name"] = self.tool_name
        if self.status is not None:
            payload["status"] = self.status
        return payload


@dataclass(slots=True)
class CompressionResult:
    """Output of TraceCompressor.compress containing decision points and score diagnostics."""

    decision_points: list[DecisionPoint]
    compression_ratio: float
    breakdown: dict[str, np.ndarray]
    combined_scores: np.ndarray
    total_steps: int
    total_chars: int = 0
    compressed_chars: int = 0

    @property
    def char_compression_ratio(self) -> float:
        """Fraction of characters retained relative to the original trace."""
        if self.total_chars <= 0:
            return 0.0
        return float(self.compressed_chars) / float(self.total_chars)

    def to_markdown(
        self,
        include_scores: bool = True,
        include_breakdown: bool = False,
    ) -> str:
        """Render decision points (and optional per-step breakdown table) as Markdown."""
        lines: list[str] = [
            "# Decision Points Summary",
            "",
            (
                f"- **Selected steps:** {len(self.decision_points)} / {self.total_steps} "
                f"(`compression_ratio={self.compression_ratio:.2f}`)"
            ),
        ]
        if self.total_chars > 0:
            lines.append(
                f"- **Characters retained:** {self.compressed_chars} / {self.total_chars} "
                f"(`char_ratio={self.char_compression_ratio:.2f}`)"
            )
        lines.append("")

        if not self.decision_points:
            lines.append("_No decision points exceeded the selection threshold._")
        else:
            for idx, dp in enumerate(self.decision_points, start=1):
                id_tag = f" `{dp.id}`" if dp.id is not None else ""
                kind_tag = f" `{dp.kind}`" if dp.kind != "thought" else ""
                if include_scores:
                    contrib = ", ".join(
                        f"{name}={val:.2f}" for name, val in dp.module_scores.items()
                    )
                    header = (
                        f"{idx}. **[Step {dp.step_index}]{id_tag}{kind_tag}** "
                        f"(score=`{dp.score:.3f}`"
                        + (f"; {contrib}" if contrib else "")
                        + ")"
                    )
                else:
                    header = f"{idx}. **[Step {dp.step_index}]{id_tag}{kind_tag}**"
                lines.append(header)
                lines.append(f"   {dp.text}")
                lines.append("")

        if include_breakdown and self.total_steps > 0 and self.breakdown:
            module_names = list(self.breakdown.keys())
            selected_set = {dp.step_index for dp in self.decision_points}
            lines.append("## Score Breakdown")
            lines.append("")
            header_cols = ["Step", "Peak", "Combined", *module_names]
            lines.append("| " + " | ".join(header_cols) + " |")
            lines.append("| " + " | ".join(["---"] * len(header_cols)) + " |")
            for step_idx in range(self.total_steps):
                peak_mark = "★" if step_idx in selected_set else ""
                comb = (
                    f"{float(self.combined_scores[step_idx]):.3f}"
                    if step_idx < len(self.combined_scores)
                    else "0.000"
                )
                mod_vals = [
                    f"{float(self.breakdown[m][step_idx]):.3f}"
                    for m in module_names
                ]
                row = [str(step_idx), peak_mark, comb, *mod_vals]
                lines.append("| " + " | ".join(row) + " |")
            lines.append("")

        return "\n".join(lines).rstrip() + "\n"

    def to_dict(self) -> dict[str, Any]:
        """Convert the full result, including NumPy score arrays, into JSON-safe types."""
        return {
            "decision_points": [dp.to_dict() for dp in self.decision_points],
            "compression_ratio": float(self.compression_ratio),
            "char_compression_ratio": float(self.char_compression_ratio),
            "total_steps": int(self.total_steps),
            "total_chars": int(self.total_chars),
            "compressed_chars": int(self.compressed_chars),
            "combined_scores": [float(x) for x in self.combined_scores.tolist()],
            "breakdown": {
                name: [float(x) for x in arr.tolist()]
                for name, arr in self.breakdown.items()
            },
        }

    def to_json(self, indent: int | None = 2) -> str:
        """Serialize CompressionResult to a UTF-8 JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)
