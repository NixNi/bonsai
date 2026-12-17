"""Ensemble score aggregation, peak detection, and TraceCompressor facade."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from scipy.signal import find_peaks

from .context import TraceContext
from .scorers import (
    BaseScorer,
    GraphCentralityScorer,
    SemanticBoundaryScorer,
    StructuralShiftScorer,
    create_scorer,
)
from .types import CompressionResult, DecisionPoint, TraceDocument, TraceStep


def normalize_scores(
    scores: np.ndarray,
    method: Literal["minmax", "zscore"] = "minmax",
) -> np.ndarray:
    """Normalize a 1D score array into ``[0, 1]`` using Min-Max or Z-score + sigmoid."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D score array, got shape {arr.shape}")

    n = arr.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if n == 1:
        return np.clip(arr, 0.0, 1.0)

    if method == "minmax":
        min_val = float(np.min(arr))
        max_val = float(np.max(arr))
        ptp = max_val - min_val
        if ptp <= 1e-12:
            return np.zeros(n, dtype=np.float64)
        return np.clip((arr - min_val) / ptp, 0.0, 1.0)

    if method == "zscore":
        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr))
        if std_val <= 1e-12:
            return np.zeros(n, dtype=np.float64)
        z = np.clip((arr - mean_val) / std_val, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    raise ValueError(f"Unsupported normalization method: {method!r}")


class DecisionPipeline:
    """Normalizes scorer outputs, aggregates weighted scores, and selects local peaks."""

    def __init__(
        self,
        peak_distance: int = 2,
        min_score: float = 0.55,
        prominence: float | None = None,
        normalization: Literal["minmax", "zscore"] = "minmax",
        include_edges: bool = True,
        kind_aware_weights: bool = True,
    ) -> None:
        if peak_distance < 1:
            raise ValueError(f"peak_distance must be >= 1, got {peak_distance}")
        if not 0.0 <= min_score <= 1.0:
            raise ValueError(f"min_score must be in [0, 1], got {min_score}")
        if prominence is not None and prominence < 0.0:
            raise ValueError(f"prominence must be >= 0, got {prominence}")
        if normalization not in ("minmax", "zscore"):
            raise ValueError(
                f"normalization must be 'minmax' or 'zscore', got {normalization!r}"
            )

        self.peak_distance = int(peak_distance)
        self.min_score = float(min_score)
        self.prominence = float(prominence) if prominence is not None else None
        self.normalization: Literal["minmax", "zscore"] = normalization
        self.include_edges = bool(include_edges)
        self.kind_aware_weights = bool(kind_aware_weights)

    def aggregate(
        self,
        raw_scores: dict[str, np.ndarray],
        weights: dict[str, float],
        *,
        step_kinds: Sequence[str] | None = None,
        scorer_kinds: dict[str, frozenset[str] | None] | None = None,
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Normalize module outputs into [0, 1] and compute weighted ensemble scores."""
        if not raw_scores:
            raise ValueError("raw_scores must not be empty")

        total_weight = float(sum(weights[name] for name in raw_scores))
        if total_weight <= 0.0:
            raise ValueError("Total weight of active scorers must be > 0")

        breakdown: dict[str, np.ndarray] = {}
        first_arr = next(iter(raw_scores.values()))
        n = first_arr.shape[0]
        combined = np.zeros(n, dtype=np.float64)

        use_kind_aware = (
            self.kind_aware_weights
            and step_kinds is not None
            and scorer_kinds is not None
        )
        if use_kind_aware:
            denom = np.zeros(n, dtype=np.float64)
            for name, scores in raw_scores.items():
                supported = scorer_kinds.get(name) if scorer_kinds is not None else None
                if supported is None:
                    mask = np.ones(n, dtype=bool)
                else:
                    mask = np.array(
                        [k in supported for k in step_kinds],  # type: ignore[union-attr]
                        dtype=bool,
                    )
                normed = np.zeros(n, dtype=np.float64)
                if np.any(mask):
                    normed[mask] = normalize_scores(
                        scores[mask], method=self.normalization
                    )
                    w = float(weights[name])
                    combined[mask] += w * normed[mask]
                    denom[mask] += w
                breakdown[name] = normed

            valid = denom > 1e-12
            combined[valid] /= denom[valid]
            combined[~valid] = 0.0

            has_thought = any(k == "thought" for k in step_kinds)
            has_tool = any(k != "thought" for k in step_kinds)
            if has_thought and has_tool:
                for group in (
                    frozenset({"thought"}),
                    frozenset({"tool_call", "tool_result"}),
                ):
                    group_mask = np.array([k in group for k in step_kinds], dtype=bool)
                    if int(np.sum(group_mask)) >= 2:
                        sub = combined[group_mask]
                        if float(np.ptp(sub)) > 1e-12:
                            combined[group_mask] = normalize_scores(
                                sub, method=self.normalization
                            )

            return breakdown, np.clip(combined, 0.0, 1.0)

        for name, scores in raw_scores.items():
            normed = normalize_scores(scores, method=self.normalization)
            breakdown[name] = normed
            combined += float(weights[name]) * normed

        combined /= total_weight
        return breakdown, np.clip(combined, 0.0, 1.0)

    def select_peaks(self, combined_scores: np.ndarray) -> np.ndarray:
        """Select non-overlapping local peak indices via ``scipy.signal.find_peaks``."""
        arr = np.asarray(combined_scores, dtype=np.float64)
        n = arr.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.intp)
        if n == 1:
            if float(arr[0]) >= self.min_score:
                return np.array([0], dtype=np.intp)
            return np.empty(0, dtype=np.intp)

        peak_kwargs: dict[str, Any] = {
            "distance": self.peak_distance,
            "height": self.min_score,
        }
        if self.prominence is not None:
            peak_kwargs["prominence"] = self.prominence

        if self.include_edges:
            pad_val = float(np.min(arr)) - 1e-9
            padded = np.concatenate(([pad_val], arr, [pad_val]))
            peaks, _ = find_peaks(padded, **peak_kwargs)
            return np.asarray(peaks - 1, dtype=np.intp)

        peaks, _ = find_peaks(arr, **peak_kwargs)
        return np.asarray(peaks, dtype=np.intp)


class TraceCompressor:
    """Plugin-based ensemble compressor turning LLM reasoning traces into Decision Points."""

    def __init__(
        self,
        scorers: Sequence[tuple[BaseScorer, float]] | None = None,
        *,
        peak_distance: int = 2,
        min_score: float = 0.55,
        prominence: float | None = None,
        normalization: Literal["minmax", "zscore"] = "minmax",
        include_edges: bool = True,
        kind_aware_weights: bool = True,
        splitter: Callable[[str], list[str]] | None = None,
    ) -> None:
        self._scorers: dict[str, tuple[BaseScorer, float]] = {}
        self.splitter = splitter
        self.pipeline = DecisionPipeline(
            peak_distance=peak_distance,
            min_score=min_score,
            prominence=prominence,
            normalization=normalization,
            include_edges=include_edges,
            kind_aware_weights=kind_aware_weights,
        )

        initial = (
            [
                (SemanticBoundaryScorer(), 0.5),
                (GraphCentralityScorer(), 0.3),
                (StructuralShiftScorer(), 0.2),
            ]
            if scorers is None
            else list(scorers)
        )
        for scorer, weight in initial:
            self.add_scorer(scorer, weight=weight, replace=False)

    @property
    def scorers(self) -> list[tuple[BaseScorer, float]]:
        """Return ordered list of ``(scorer, weight)`` pairs."""
        return list(self._scorers.values())

    @property
    def scorer_names(self) -> list[str]:
        """Return registered scorer names in pipeline execution order."""
        return list(self._scorers.keys())

    def add_scorer(
        self,
        scorer: BaseScorer,
        weight: float = 1.0,
        *,
        replace: bool = False,
    ) -> TraceCompressor:
        """Add (or replace) a scorer module and its ensemble weight."""
        if not isinstance(scorer, BaseScorer):
            raise TypeError(f"Expected BaseScorer instance, got {type(scorer).__name__}")
        if weight < 0.0:
            raise ValueError(f"Scorer weight must be >= 0, got {weight}")
        if scorer.name in self._scorers and not replace:
            raise ValueError(
                f"Scorer '{scorer.name}' is already registered; pass replace=True to overwrite"
            )
        self._scorers[scorer.name] = (scorer, float(weight))
        return self

    def remove_scorer(self, name: str) -> BaseScorer:
        """Remove a scorer by name and return it."""
        if name not in self._scorers:
            raise KeyError(f"Scorer '{name}' is not in this TraceCompressor")
        scorer, _ = self._scorers.pop(name)
        return scorer

    def get_scorer(self, name: str) -> BaseScorer:
        """Retrieve an attached scorer instance by name."""
        if name not in self._scorers:
            raise KeyError(f"Scorer '{name}' is not in this TraceCompressor")
        return self._scorers[name][0]

    def set_weight(self, name: str, weight: float) -> TraceCompressor:
        """Update the weight of an attached scorer."""
        if name not in self._scorers:
            raise KeyError(f"Scorer '{name}' is not in this TraceCompressor")
        if weight < 0.0:
            raise ValueError(f"Scorer weight must be >= 0, got {weight}")
        scorer, _ = self._scorers[name]
        self._scorers[name] = (scorer, float(weight))
        return self

    @classmethod
    def from_config(
        cls,
        config_path: str | Path,
        preset: str | None = None,
    ) -> TraceCompressor:
        """Build a TraceCompressor from a YAML configuration file and optional preset."""
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if not isinstance(data, dict):
            raise ValueError(f"Config file {path} must define a YAML mapping")
        return cls.from_dict(data, preset=preset)

    @classmethod
    def from_dict(
        cls,
        config: dict[str, Any],
        preset: str | None = None,
    ) -> TraceCompressor:
        """Build a TraceCompressor from an in-memory configuration dictionary."""
        if "presets" in config:
            presets = config["presets"]
            if not isinstance(presets, dict) or not presets:
                raise ValueError("'presets' must be a non-empty mapping")
            chosen = preset or config.get("default_preset")
            if not chosen:
                chosen = next(iter(presets))
            if chosen not in presets:
                available = ", ".join(sorted(presets))
                raise KeyError(f"Unknown preset '{chosen}'. Available: {available}")
            section = presets[chosen]
        else:
            if preset is not None:
                raise KeyError(
                    f"Preset '{preset}' requested, but config has no 'presets' section"
                )
            section = config

        if not isinstance(section, dict):
            raise ValueError("Preset/config section must be a mapping")

        pipeline_cfg = dict(section.get("pipeline", {}))
        scorer_entries = section.get("scorers", [])
        if not isinstance(scorer_entries, list):
            raise ValueError("'scorers' must be a list of scorer configurations")

        built_scorers: list[tuple[BaseScorer, float]] = []
        for entry in scorer_entries:
            if not isinstance(entry, dict):
                raise ValueError(f"Each scorer entry must be a mapping, got {entry!r}")
            if not entry.get("enabled", True):
                continue
            name = entry.get("name")
            if not name or not isinstance(name, str):
                raise ValueError(f"Scorer entry missing valid 'name': {entry!r}")
            weight = float(entry.get("weight", 1.0))
            params = dict(entry.get("params") or {})
            built_scorers.append((create_scorer(name, params), weight))

        return cls(
            scorers=built_scorers,
            peak_distance=pipeline_cfg.get("peak_distance", 2),
            min_score=pipeline_cfg.get("min_score", 0.55),
            prominence=pipeline_cfg.get("prominence", None),
            normalization=pipeline_cfg.get("normalization", "minmax"),
            include_edges=pipeline_cfg.get("include_edges", True),
            kind_aware_weights=pipeline_cfg.get("kind_aware_weights", True),
        )

    def _coerce_document(
        self,
        source: str | Sequence[str | TraceStep] | TraceDocument,
    ) -> TraceDocument:
        if isinstance(source, TraceDocument):
            return source
        if isinstance(source, str):
            return TraceDocument.from_text(source, splitter=self.splitter)
        if isinstance(source, Sequence):
            return TraceDocument.from_steps(source)
        raise TypeError(
            "source must be str, Sequence[str | TraceStep], or TraceDocument; "
            f"got {type(source).__name__}"
        )

    def compress(
        self,
        source: str | Sequence[str | TraceStep] | TraceDocument,
    ) -> CompressionResult:
        """Score all steps in ``source`` and extract key DecisionPoints."""
        if not self._scorers:
            raise ValueError("Cannot compress with zero scorers configured")

        total_weight = sum(weight for _, weight in self._scorers.values())
        if total_weight <= 0.0:
            raise ValueError("Total weight of active scorers must be > 0")

        doc = self._coerce_document(source)
        n = len(doc)
        display_texts = [
            step.text if step.text.strip() else step.as_semantic_text()
            for step in doc.steps
        ]
        total_chars = sum(len(text) for text in display_texts)

        if n == 0:
            empty_breakdown = {
                name: np.empty(0, dtype=np.float64) for name in self._scorers
            }
            return CompressionResult(
                decision_points=[],
                compression_ratio=0.0,
                breakdown=empty_breakdown,
                combined_scores=np.empty(0, dtype=np.float64),
                total_steps=0,
                total_chars=0,
                compressed_chars=0,
            )

        ctx = TraceContext(doc)
        raw_scores: dict[str, np.ndarray] = {}
        weights: dict[str, float] = {}

        for name, (scorer, weight) in self._scorers.items():
            arr = np.asarray(scorer.score(ctx), dtype=np.float64)
            if arr.shape != (n,):
                raise ValueError(
                    f"Scorer '{name}' returned shape {arr.shape}, expected ({n},)"
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Scorer '{name}' produced non-finite values")
            raw_scores[name] = arr
            weights[name] = weight

        step_kinds = [step.kind for step in doc.steps]
        scorer_kinds = {
            name: getattr(scorer, "supported_kinds", None)
            for name, (scorer, _) in self._scorers.items()
        }
        breakdown, combined_scores = self.pipeline.aggregate(
            raw_scores,
            weights,
            step_kinds=step_kinds,
            scorer_kinds=scorer_kinds,
        )
        peak_indices = self.pipeline.select_peaks(combined_scores)

        decision_points: list[DecisionPoint] = []
        for idx_raw in peak_indices.tolist():
            idx = int(idx_raw)
            step = doc.steps[idx]
            module_scores = {
                name: float(breakdown[name][idx]) for name in self._scorers
            }
            decision_points.append(
                DecisionPoint(
                    step_index=idx,
                    text=display_texts[idx],
                    score=float(combined_scores[idx]),
                    module_scores=module_scores,
                    id=step.id,
                    metadata=dict(step.metadata) if step.metadata is not None else None,
                    kind=step.kind,
                    tool_name=step.tool_name,
                    status=step.status,
                )
            )

        compressed_chars = sum(len(dp.text) for dp in decision_points)
        compression_ratio = float(len(decision_points)) / float(n)

        return CompressionResult(
            decision_points=decision_points,
            compression_ratio=compression_ratio,
            breakdown=breakdown,
            combined_scores=combined_scores,
            total_steps=n,
            total_chars=total_chars,
            compressed_chars=compressed_chars,
        )
