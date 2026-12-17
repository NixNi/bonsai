"""Strictly typed public data contracts for trace_compressor."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .splitter import split_trace_text


@dataclass(frozen=True, slots=True)
class TraceStep:
    """Single step in a reasoning trace with optional caller ID and metadata."""

    text: str
    id: str | None = None
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError(f"TraceStep.text must be str, got {type(self.text).__name__}")
        if self.metadata is not None and not isinstance(self.metadata, dict):
            raise TypeError(
                f"TraceStep.metadata must be dict or None, got {type(self.metadata).__name__}"
            )


@dataclass(slots=True)
class TraceDocument:
    """Ordered collection of reasoning steps with optional document metadata."""

    steps: list[TraceStep] = field(default_factory=list)
    metadata: dict[str, Any] | None = None

    @property
    def texts(self) -> list[str]:
        """Return step texts in original order."""
        return [step.text for step in self.steps]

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
                if item.text.strip():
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
    """Key reasoning step selected as a decision point."""

    step_index: int
    text: str
    score: float
    module_scores: dict[str, float]
    id: str | None = None
    metadata: dict[str, Any] | None = None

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
                if include_scores:
                    contrib = ", ".join(
                        f"{name}={val:.2f}" for name, val in dp.module_scores.items()
                    )
                    header = (
                        f"{idx}. **[Step {dp.step_index}]{id_tag}** "
                        f"(score=`{dp.score:.3f}`"
                        + (f"; {contrib}" if contrib else "")
                        + ")"
                    )
                else:
                    header = f"{idx}. **[Step {dp.step_index}]{id_tag}**"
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
