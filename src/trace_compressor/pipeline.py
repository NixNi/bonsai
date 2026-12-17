"""Ensemble score aggregation, peak detection, and TraceCompressor facade."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import inspect
import math
from pathlib import Path
import re
from typing import Any, Literal

import numpy as np
import yaml
from scipy.signal import find_peaks

from .context import TraceContext
from .embeddings import l2_normalize_rows
from .scorers import (
    SCORER_REGISTRY,
    BaseScorer,
    GraphCentralityScorer,
    SemanticBoundaryScorer,
    StructuralShiftScorer,
    create_scorer,
)
from .types import CompressionResult, DecisionPoint, TraceDocument, TraceStep

_URL_SCHEME_RE = re.compile(r"^https?://", re.IGNORECASE)
_TOOL_ARG_SPLIT_RE = re.compile(r"[\s/\\?&=:,'\"()\[\]{}|;]+")
_STRUCTURED_TARGET_KEYS = (
    "url",
    "uri",
    "href",
    "path",
    "file",
    "file_path",
    "ref",
    "selector",
)
_ToolSignature = tuple[str, frozenset[str], tuple[str, str] | None]


def _extract_tool_dedup_signature(step: TraceStep) -> _ToolSignature | None:
    if step.kind == "thought":
        return None
    tool_name = (step.tool_name or "").strip().lower()
    tokens: set[str] = set()
    target: tuple[str, str] | None = None

    def _collect(val: Any) -> None:
        if val is None or isinstance(val, bool):
            return
        if isinstance(val, dict):
            for v in val.values():
                _collect(v)
        elif isinstance(val, (list, tuple, set)):
            for item in val:
                _collect(item)
        else:
            cleaned = _URL_SCHEME_RE.sub("", str(val).strip())
            for part in _TOOL_ARG_SPLIT_RE.split(cleaned):
                low = part.lower()
                if low:
                    tokens.add(low)

    if step.tool_args:
        _collect(step.tool_args)
        for key in _STRUCTURED_TARGET_KEYS:
            raw_val = step.tool_args.get(key)
            if isinstance(raw_val, str) and raw_val.strip():
                norm_val = raw_val.strip().lower().rstrip("/") or "/"
                target = (key, norm_val)
                break
    return (tool_name, frozenset(tokens), target)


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
        dedup_similarity_threshold: float | None = None,
        tool_dedup_similarity_threshold: float | None = None,
        tool_dedup_min_arg_jaccard: float = 0.0,
        protect_distinct_tool_targets: bool = False,
        modality_aware_peaks: bool = False,
        error_step_penalty: float = 1.0,
        min_peaks: int = 0,
        min_peak_score_floor: float = 0.15,
        max_peaks: int | None = None,
        min_ratio: float | None = None,
        max_ratio: float | None = None,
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
        if dedup_similarity_threshold is not None and not (
            0.0 < dedup_similarity_threshold <= 1.0
        ):
            raise ValueError(
                "dedup_similarity_threshold must be in (0, 1], "
                f"got {dedup_similarity_threshold}"
            )
        if tool_dedup_similarity_threshold is not None and not (
            0.0 < tool_dedup_similarity_threshold <= 1.0
        ):
            raise ValueError(
                "tool_dedup_similarity_threshold must be in (0, 1], "
                f"got {tool_dedup_similarity_threshold}"
            )
        if not 0.0 <= tool_dedup_min_arg_jaccard <= 1.0:
            raise ValueError(
                "tool_dedup_min_arg_jaccard must be in [0, 1], "
                f"got {tool_dedup_min_arg_jaccard}"
            )
        if not 0.0 <= error_step_penalty <= 1.0:
            raise ValueError(
                f"error_step_penalty must be in [0, 1], got {error_step_penalty}"
            )
        if min_peaks < 0:
            raise ValueError(f"min_peaks must be >= 0, got {min_peaks}")
        if not 0.0 <= min_peak_score_floor <= 1.0:
            raise ValueError(
                f"min_peak_score_floor must be in [0, 1], got {min_peak_score_floor}"
            )
        if max_peaks is not None and max_peaks < 1:
            raise ValueError(f"max_peaks must be >= 1, got {max_peaks}")
        if min_ratio is not None and not (0.0 < min_ratio <= 1.0):
            raise ValueError(f"min_ratio must be in (0, 1], got {min_ratio}")
        if max_ratio is not None and not (0.0 < max_ratio <= 1.0):
            raise ValueError(f"max_ratio must be in (0, 1], got {max_ratio}")
        if min_ratio is not None and max_ratio is not None and min_ratio > max_ratio:
            raise ValueError(
                f"min_ratio ({min_ratio}) must be <= max_ratio ({max_ratio})"
            )

        self.peak_distance = int(peak_distance)
        self.min_score = float(min_score)
        self.prominence = float(prominence) if prominence is not None else None
        self.normalization: Literal["minmax", "zscore"] = normalization
        self.include_edges = bool(include_edges)
        self.kind_aware_weights = bool(kind_aware_weights)
        self.dedup_similarity_threshold = (
            float(dedup_similarity_threshold)
            if dedup_similarity_threshold is not None
            else None
        )
        self.tool_dedup_similarity_threshold = (
            float(tool_dedup_similarity_threshold)
            if tool_dedup_similarity_threshold is not None
            else None
        )
        self.tool_dedup_min_arg_jaccard = float(tool_dedup_min_arg_jaccard)
        self.protect_distinct_tool_targets = bool(protect_distinct_tool_targets)
        self.modality_aware_peaks = bool(modality_aware_peaks)
        self.error_step_penalty = float(error_step_penalty)
        self.min_peaks = int(min_peaks)
        self.min_peak_score_floor = float(min_peak_score_floor)
        self.max_peaks = int(max_peaks) if max_peaks is not None else None
        self.min_ratio = float(min_ratio) if min_ratio is not None else None
        self.max_ratio = float(max_ratio) if max_ratio is not None else None

    def aggregate(
        self,
        raw_scores: dict[str, np.ndarray],
        weights: dict[str, float],
        *,
        step_kinds: Sequence[str] | None = None,
        scorer_kinds: dict[str, frozenset[str] | None] | None = None,
        step_statuses: Sequence[str | None] | None = None,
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
        else:
            for name, scores in raw_scores.items():
                normed = normalize_scores(scores, method=self.normalization)
                breakdown[name] = normed
                combined += float(weights[name]) * normed

            combined /= total_weight

        if self.error_step_penalty < 1.0 and step_statuses is not None:
            err_mask = np.array([st == "error" for st in step_statuses], dtype=bool)
            if np.any(err_mask):
                combined[err_mask] *= self.error_step_penalty

        return breakdown, np.clip(combined, 0.0, 1.0)

    def _find_local_peaks(
        self,
        arr: np.ndarray,
        height: float,
        prominence: float | None,
    ) -> np.ndarray:
        n = arr.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.intp)
        if n == 1:
            if float(arr[0]) >= height:
                return np.array([0], dtype=np.intp)
            return np.empty(0, dtype=np.intp)

        peak_kwargs: dict[str, Any] = {
            "distance": self.peak_distance,
            "height": height,
        }
        if prominence is not None:
            peak_kwargs["prominence"] = prominence

        if self.include_edges:
            pad_val = float(np.min(arr)) - 1e-9
            padded = np.concatenate(([pad_val], arr, [pad_val]))
            peaks, _ = find_peaks(padded, **peak_kwargs)
            return np.asarray(peaks - 1, dtype=np.intp)

        peaks, _ = find_peaks(arr, **peak_kwargs)
        return np.asarray(peaks, dtype=np.intp)

    def _is_duplicate(
        self,
        idx: int,
        kept_idx: int,
        norm_embs: np.ndarray,
        step_kinds: Sequence[str] | None,
        tool_signatures: Sequence[_ToolSignature | None] | None,
    ) -> bool:
        both_tools = (
            step_kinds is not None
            and step_kinds[idx] != "thought"
            and step_kinds[kept_idx] != "thought"
        )
        if both_tools:
            if self.protect_distinct_tool_targets and tool_signatures is not None:
                sig_a = tool_signatures[idx]
                sig_b = tool_signatures[kept_idx]
                if (
                    sig_a is not None
                    and sig_b is not None
                    and sig_a[0] == sig_b[0]
                    and sig_a[2] is not None
                    and sig_b[2] is not None
                    and sig_a[2] != sig_b[2]
                ):
                    return False

            thresh = (
                self.tool_dedup_similarity_threshold
                if self.tool_dedup_similarity_threshold is not None
                else self.dedup_similarity_threshold
            )
            if thresh is None:
                return False
            sim = float(np.dot(norm_embs[idx], norm_embs[kept_idx]))
            if sim < thresh:
                return False
            if self.tool_dedup_min_arg_jaccard > 0.0 and tool_signatures is not None:
                sig_a = tool_signatures[idx]
                sig_b = tool_signatures[kept_idx]
                if sig_a is not None and sig_b is not None:
                    if sig_a[0] != sig_b[0]:
                        return False
                    args_a, args_b = sig_a[1], sig_b[1]
                    if not args_a and not args_b:
                        jaccard = 1.0
                    else:
                        union = args_a | args_b
                        jaccard = (
                            float(len(args_a & args_b)) / float(len(union))
                            if union
                            else 1.0
                        )
                    return jaccard >= self.tool_dedup_min_arg_jaccard
            return True

        if self.dedup_similarity_threshold is None:
            return False
        sim = float(np.dot(norm_embs[idx], norm_embs[kept_idx]))
        return sim >= self.dedup_similarity_threshold

    def _deduplicate_peaks(
        self,
        candidates: np.ndarray,
        arr: np.ndarray,
        norm_embs: np.ndarray | None,
        step_kinds: Sequence[str] | None = None,
        tool_signatures: Sequence[_ToolSignature | None] | None = None,
    ) -> np.ndarray:
        has_thresh = (
            self.dedup_similarity_threshold is not None
            or self.tool_dedup_similarity_threshold is not None
        )
        if not has_thresh or norm_embs is None or len(candidates) <= 1:
            return candidates

        order = np.argsort(-arr[candidates], kind="stable")
        kept: list[int] = []
        for pos in order.tolist():
            idx = int(candidates[pos])
            if not any(
                self._is_duplicate(idx, k, norm_embs, step_kinds, tool_signatures)
                for k in kept
            ):
                kept.append(idx)
        return np.sort(np.asarray(kept, dtype=np.intp))

    def select_peaks(
        self,
        combined_scores: np.ndarray,
        *,
        embeddings: np.ndarray | None = None,
        step_kinds: Sequence[str] | None = None,
        tool_signatures: Sequence[_ToolSignature | None] | None = None,
    ) -> np.ndarray:
        """Select non-overlapping, optionally semantically deduplicated local peak indices."""
        arr = np.asarray(combined_scores, dtype=np.float64)
        n = arr.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.intp)

        norm_embs: np.ndarray | None = None
        if (
            embeddings is not None
            and embeddings.ndim == 2
            and embeddings.shape[0] == n
        ):
            norm_embs = l2_normalize_rows(embeddings)

        use_modality_streams = (
            self.modality_aware_peaks
            and step_kinds is not None
            and any(k == "thought" for k in step_kinds)
            and any(k != "thought" for k in step_kinds)
        )

        if use_modality_streams:
            assert step_kinds is not None
            thought_idx = np.array(
                [i for i, k in enumerate(step_kinds) if k == "thought"],
                dtype=np.intp,
            )
            tool_idx = np.array(
                [i for i, k in enumerate(step_kinds) if k != "thought"],
                dtype=np.intp,
            )
            stream_pos: dict[int, tuple[int, int]] = {}
            for pos, orig in enumerate(thought_idx.tolist()):
                stream_pos[orig] = (0, pos)
            for pos, orig in enumerate(tool_idx.tolist()):
                stream_pos[orig] = (1, pos)

            def _find_stream_candidates(
                height: float, prominence: float | None
            ) -> np.ndarray:
                t_local = self._find_local_peaks(arr[thought_idx], height, prominence)
                l_local = self._find_local_peaks(arr[tool_idx], height, prominence)
                return np.sort(
                    np.concatenate((thought_idx[t_local], tool_idx[l_local])).astype(
                        np.intp
                    )
                )

            selected = self._deduplicate_peaks(
                _find_stream_candidates(self.min_score, self.prominence),
                arr,
                norm_embs,
                step_kinds,
                tool_signatures,
            )
        else:
            selected = self._deduplicate_peaks(
                self._find_local_peaks(arr, self.min_score, self.prominence),
                arr,
                norm_embs,
                step_kinds,
                tool_signatures,
            )

        min_target = min(
            n,
            max(
                self.min_peaks,
                math.ceil(n * self.min_ratio) if self.min_ratio is not None else 0,
            ),
        )
        cap_candidates = [
            c
            for c in (
                self.max_peaks,
                max(1, math.ceil(n * self.max_ratio))
                if self.max_ratio is not None
                else None,
            )
            if c is not None
        ]
        max_cap: int | None = min(n, min(cap_candidates)) if cap_candidates else None
        if max_cap is not None:
            min_target = min(min_target, max_cap)

        if min_target > 0 and len(selected) < min_target:
            floor = min(self.min_score, self.min_peak_score_floor)
            relaxed_prom = (
                self.prominence * 0.5 if self.prominence is not None else None
            )
            if use_modality_streams:
                relaxed = np.sort(
                    np.concatenate(
                        (
                            thought_idx[
                                self._find_local_peaks(
                                    arr[thought_idx], floor, relaxed_prom
                                )
                            ],
                            tool_idx[
                                self._find_local_peaks(
                                    arr[tool_idx], floor, relaxed_prom
                                )
                            ],
                        )
                    ).astype(np.intp)
                )
            else:
                relaxed = self._find_local_peaks(arr, floor, relaxed_prom)

            order = np.argsort(-arr[relaxed], kind="stable")
            kept = [int(x) for x in selected.tolist()]
            kept_set = set(kept)
            for pos in order.tolist():
                cand = int(relaxed[pos])
                if cand in kept_set:
                    continue
                if use_modality_streams:
                    cand_stream, cand_pos = stream_pos[cand]
                    if any(
                        stream_pos[k][0] == cand_stream
                        and abs(stream_pos[k][1] - cand_pos) < self.peak_distance
                        for k in kept
                    ):
                        continue
                elif any(abs(cand - k) < self.peak_distance for k in kept):
                    continue
                if norm_embs is not None and any(
                    self._is_duplicate(cand, k, norm_embs, step_kinds, tool_signatures)
                    for k in kept
                ):
                    continue
                kept.append(cand)
                kept_set.add(cand)
                if len(kept) >= min_target:
                    break
            selected = np.sort(np.asarray(kept, dtype=np.intp))

        if max_cap is not None and len(selected) > max_cap:
            top_positions = np.argsort(-arr[selected], kind="stable")[:max_cap]
            selected = np.sort(selected[top_positions])

        return selected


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
        dedup_similarity_threshold: float | None = None,
        tool_dedup_similarity_threshold: float | None = None,
        tool_dedup_min_arg_jaccard: float = 0.0,
        protect_distinct_tool_targets: bool = False,
        modality_aware_peaks: bool = False,
        error_step_penalty: float = 1.0,
        min_peaks: int = 0,
        min_peak_score_floor: float = 0.15,
        max_peaks: int | None = None,
        min_ratio: float | None = None,
        max_ratio: float | None = None,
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
            dedup_similarity_threshold=dedup_similarity_threshold,
            tool_dedup_similarity_threshold=tool_dedup_similarity_threshold,
            tool_dedup_min_arg_jaccard=tool_dedup_min_arg_jaccard,
            protect_distinct_tool_targets=protect_distinct_tool_targets,
            modality_aware_peaks=modality_aware_peaks,
            error_step_penalty=error_step_penalty,
            min_peaks=min_peaks,
            min_peak_score_floor=min_peak_score_floor,
            max_peaks=max_peaks,
            min_ratio=min_ratio,
            max_ratio=max_ratio,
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
        *,
        models_dir: str | Path | None = None,
        local_files_only: bool | None = None,
    ) -> TraceCompressor:
        """Build a TraceCompressor from a YAML configuration file and optional preset."""
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if not isinstance(data, dict):
            raise ValueError(f"Config file {path} must define a YAML mapping")
        return cls.from_dict(
            data,
            preset=preset,
            models_dir=models_dir,
            local_files_only=local_files_only,
        )

    @classmethod
    def from_dict(
        cls,
        config: dict[str, Any],
        preset: str | None = None,
        *,
        models_dir: str | Path | None = None,
        local_files_only: bool | None = None,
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

        effective_models_dir = (
            models_dir
            if models_dir is not None
            else section.get("models_dir", config.get("models_dir"))
        )
        effective_offline = (
            local_files_only
            if local_files_only is not None
            else section.get("local_files_only", config.get("local_files_only"))
        )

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

            scorer_cls = SCORER_REGISTRY.get(name)
            if scorer_cls is not None and (
                effective_models_dir is not None or effective_offline is not None
            ):
                sig_params = inspect.signature(scorer_cls.__init__).parameters
                if (
                    effective_models_dir is not None
                    and "models_dir" in sig_params
                    and "models_dir" not in params
                ):
                    params["models_dir"] = effective_models_dir
                if (
                    effective_offline is not None
                    and "local_files_only" in sig_params
                    and "local_files_only" not in params
                ):
                    params["local_files_only"] = bool(effective_offline)

            built_scorers.append((create_scorer(name, params), weight))

        return cls(
            scorers=built_scorers,
            peak_distance=pipeline_cfg.get("peak_distance", 2),
            min_score=pipeline_cfg.get("min_score", 0.55),
            prominence=pipeline_cfg.get("prominence", None),
            normalization=pipeline_cfg.get("normalization", "minmax"),
            include_edges=pipeline_cfg.get("include_edges", True),
            kind_aware_weights=pipeline_cfg.get("kind_aware_weights", True),
            dedup_similarity_threshold=pipeline_cfg.get(
                "dedup_similarity_threshold", None
            ),
            tool_dedup_similarity_threshold=pipeline_cfg.get(
                "tool_dedup_similarity_threshold", None
            ),
            tool_dedup_min_arg_jaccard=pipeline_cfg.get(
                "tool_dedup_min_arg_jaccard", 0.0
            ),
            protect_distinct_tool_targets=pipeline_cfg.get(
                "protect_distinct_tool_targets", False
            ),
            modality_aware_peaks=pipeline_cfg.get("modality_aware_peaks", False),
            error_step_penalty=pipeline_cfg.get("error_step_penalty", 1.0),
            min_peaks=pipeline_cfg.get("min_peaks", 0),
            min_peak_score_floor=pipeline_cfg.get("min_peak_score_floor", 0.15),
            max_peaks=pipeline_cfg.get("max_peaks", None),
            min_ratio=pipeline_cfg.get("min_ratio", None),
            max_ratio=pipeline_cfg.get("max_ratio", None),
        )

    def _get_cached_embeddings(self, ctx: TraceContext) -> np.ndarray | None:
        for scorer, _ in self._scorers.values():
            key = getattr(scorer, "embedding_cache_key", None)
            if isinstance(key, str) and ctx.has(key):
                arr = np.asarray(ctx.get(key), dtype=np.float64)
                if arr.ndim == 2 and arr.shape[0] == ctx.num_steps:
                    return arr
        return None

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
        step_statuses = [step.status for step in doc.steps]
        scorer_kinds = {
            name: getattr(scorer, "supported_kinds", None)
            for name, (scorer, _) in self._scorers.items()
        }
        breakdown, combined_scores = self.pipeline.aggregate(
            raw_scores,
            weights,
            step_kinds=step_kinds,
            scorer_kinds=scorer_kinds,
            step_statuses=step_statuses,
        )
        cached_embeddings = self._get_cached_embeddings(ctx)
        tool_signatures = [_extract_tool_dedup_signature(s) for s in doc.steps]
        peak_indices = self.pipeline.select_peaks(
            combined_scores,
            embeddings=cached_embeddings,
            step_kinds=step_kinds,
            tool_signatures=tool_signatures,
        )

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
