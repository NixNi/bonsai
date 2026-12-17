"""Fast offline random + coordinate search weight/threshold tuner on dev/test splits."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from trace_compressor import DecisionPipeline, TraceCompressor, TraceContext
from trace_compressor.pipeline import _extract_tool_dedup_signature

from .dataset import BenchmarkTrace, get_benchmark_traces, load_jsonl_traces
from .evaluate import (
    PRESET_TO_MODE,
    PresetBenchmarkReport,
    TraceEvalResult,
    _has_terminal_action,
    summarize_results,
)


@dataclass(frozen=True)
class _CachedTraceInputs:
    trace: BenchmarkTrace
    raw_scores: dict[str, np.ndarray]
    step_kinds: list[str]
    step_statuses: list[str | None]
    scorer_kinds: dict[str, frozenset[str] | None]
    embeddings: np.ndarray | None
    tool_signatures: list[Any]
    sim_matrix: np.ndarray | None


@dataclass(frozen=True)
class TuneResult:
    """Best tuned weights and thresholds along with dev and held-out test reports."""

    preset: str
    best_weights: dict[str, float]
    best_min_score: float
    best_prominence: float
    baseline_dev: PresetBenchmarkReport
    tuned_dev: PresetBenchmarkReport
    baseline_test: PresetBenchmarkReport | None
    tuned_test: PresetBenchmarkReport | None


def _build_cache(
    compressor: TraceCompressor,
    traces: Sequence[BenchmarkTrace],
) -> list[_CachedTraceInputs]:
    cached: list[_CachedTraceInputs] = []
    scorer_kinds = {
        name: getattr(scorer, "supported_kinds", None)
        for name, (scorer, _) in compressor._scorers.items()
    }
    embedder = None
    for scorer, _ in compressor.scorers:
        emb = getattr(scorer, "embedder", None)
        if emb is not None:
            embedder = emb
            break

    for tr in traces:
        ctx = TraceContext(tr.document)
        raw_scores = {
            name: np.asarray(scorer.score(ctx), dtype=np.float64)
            for name, (scorer, _) in compressor._scorers.items()
        }
        embs = compressor._get_cached_embeddings(ctx)
        if embs is None and embedder is not None and len(tr.document) > 0:
            embs = np.asarray(embedder.encode(ctx.semantic_texts), dtype=np.float64)

        sim_matrix = None
        if embs is not None and embs.ndim == 2 and embs.shape[0] == len(tr.document):
            from trace_compressor.embeddings import l2_normalize_rows

            norm = l2_normalize_rows(embs)
            sim_matrix = norm @ norm.T

        cached.append(
            _CachedTraceInputs(
                trace=tr,
                raw_scores=raw_scores,
                step_kinds=[s.kind for s in tr.document.steps],
                step_statuses=[s.status for s in tr.document.steps],
                scorer_kinds=scorer_kinds,
                embeddings=embs,
                tool_signatures=[
                    _extract_tool_dedup_signature(s) for s in tr.document.steps
                ],
                sim_matrix=sim_matrix,
            )
        )
    return cached


def _eval_cached(
    preset: str,
    split: str,
    base_pipeline: DecisionPipeline,
    cached_items: Sequence[_CachedTraceInputs],
    weights: dict[str, float],
    min_score: float,
    prominence: float,
) -> PresetBenchmarkReport:
    pipe = DecisionPipeline(
        peak_distance=base_pipeline.peak_distance,
        min_score=min_score,
        prominence=prominence,
        normalization=base_pipeline.normalization,
        include_edges=base_pipeline.include_edges,
        kind_aware_weights=base_pipeline.kind_aware_weights,
        dedup_similarity_threshold=base_pipeline.dedup_similarity_threshold,
        tool_dedup_similarity_threshold=base_pipeline.tool_dedup_similarity_threshold,
        tool_dedup_min_arg_jaccard=base_pipeline.tool_dedup_min_arg_jaccard,
        protect_distinct_tool_targets=base_pipeline.protect_distinct_tool_targets,
        modality_aware_peaks=base_pipeline.modality_aware_peaks,
        error_step_penalty=base_pipeline.error_step_penalty,
        min_peaks=base_pipeline.min_peaks,
        min_peak_score_floor=base_pipeline.min_peak_score_floor,
        max_peaks=base_pipeline.max_peaks,
        min_ratio=base_pipeline.min_ratio,
        max_ratio=base_pipeline.max_ratio,
    )
    evals: list[TraceEvalResult] = []
    for item in cached_items:
        _, combined = pipe.aggregate(
            item.raw_scores,
            weights,
            step_kinds=item.step_kinds,
            scorer_kinds=item.scorer_kinds,
            step_statuses=item.step_statuses,
        )
        peaks = pipe.select_peaks(
            combined,
            embeddings=item.embeddings,
            step_kinds=item.step_kinds,
            tool_signatures=item.tool_signatures,
        )
        sel = tuple(int(x) for x in peaks.tolist())
        sel_set = set(sel)
        tr = item.trace
        n = len(tr.document)

        group_hits = sum(
            1 for grp in tr.must_keep_groups if any(idx in sel_set for idx in grp)
        )
        total_groups = len(tr.must_keep_groups)
        group_recall = float(group_hits) / float(total_groups) if total_groups else 1.0
        noise_hits = len(sel_set & tr.must_avoid)
        noise_rate = float(noise_hits) / float(len(sel_set)) if sel_set else 0.0
        err_dps = sum(1 for idx in sel if item.step_statuses[idx] == "error")

        real_dup_pairs = 0
        dup_threshold = (
            base_pipeline.dedup_similarity_threshold
            if base_pipeline.dedup_similarity_threshold is not None
            else 0.94
        )
        if item.sim_matrix is not None and len(sel) >= 2:
            for a in range(len(sel)):
                for b in range(a + 1, len(sel)):
                    ia, ib = sel[a], sel[b]
                    if float(item.sim_matrix[ia, ib]) >= dup_threshold:
                        sa = item.tool_signatures[ia]
                        sb = item.tool_signatures[ib]
                        distinct_target = (
                            sa is not None
                            and sb is not None
                            and sa[0] == sb[0]
                            and sa[2] is not None
                            and sb[2] is not None
                            and sa[2] != sb[2]
                        )
                        if not distinct_target:
                            real_dup_pairs += 1

        term_idx = _has_terminal_action(tr)
        missed_terminal = term_idx is not None and term_idx not in sel_set
        dp_thoughts = sum(1 for idx in sel if item.step_kinds[idx] == "thought")
        dp_tools = len(sel) - dp_thoughts

        evals.append(
            TraceEvalResult(
                id=tr.id,
                split=tr.split,
                mode=tr.mode,
                domain=tr.domain,
                language=tr.language,
                total_steps=n,
                selected_steps=len(sel),
                compression_ratio=float(len(sel)) / float(n) if n else 0.0,
                latency_ms=0.0,
                group_hits=group_hits,
                total_groups=total_groups,
                group_recall=group_recall,
                noise_hits=noise_hits,
                noise_rate=noise_rate,
                err_dps=err_dps,
                real_dup_pairs=real_dup_pairs,
                missed_terminal=missed_terminal,
                dp_thoughts=dp_thoughts,
                dp_tools=dp_tools,
                selected_indices=sel,
            )
        )
    return summarize_results(preset, split, evals)


def _normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    if total <= 1e-12:
        uniform = 1.0 / float(len(weights))
        return {k: uniform for k in weights}
    return {k: round(v / total, 4) for k, v in weights.items()}


def tune_preset(
    compressor: TraceCompressor,
    *,
    preset: str = "custom",
    dev_traces: Sequence[BenchmarkTrace],
    test_traces: Sequence[BenchmarkTrace] = (),
    trials: int = 40,
    seed: int = 42,
) -> TuneResult:
    """Tune scorer weights and peak thresholds on ``dev_traces`` and verify on ``test_traces``."""
    if not dev_traces:
        raise ValueError("dev_traces must not be empty")

    dev_cache = _build_cache(compressor, dev_traces)
    test_cache = _build_cache(compressor, test_traces) if test_traces else []

    base_weights = {name: weight for name, (_, weight) in compressor._scorers.items()}
    base_min = compressor.pipeline.min_score
    base_prom = compressor.pipeline.prominence or 0.05

    baseline_dev = _eval_cached(
        preset, "dev", compressor.pipeline, dev_cache, base_weights, base_min, base_prom
    )
    best_weights = dict(base_weights)
    best_min = base_min
    best_prom = base_prom
    best_report = baseline_dev

    rng = np.random.default_rng(seed)
    names = list(base_weights.keys())

    # Phase 1: Dirichlet / jitter search around baseline weights & thresholds
    for _ in range(max(1, trials)):
        if rng.random() < 0.65:
            cand_w = {
                k: max(0.03, base_weights[k] * float(rng.uniform(0.55, 1.55)))
                for k in names
            }
        else:
            alpha = np.array([max(0.5, base_weights[k] * 8.0) for k in names])
            sampled = rng.dirichlet(alpha)
            cand_w = {k: max(0.03, float(v)) for k, v in zip(names, sampled, strict=True)}
        cand_w = _normalize_weights(cand_w)

        cand_min = float(np.clip(base_min + float(rng.uniform(-0.12, 0.12)), 0.20, 0.78))
        cand_prom = float(np.clip(base_prom + float(rng.uniform(-0.03, 0.04)), 0.02, 0.16))

        rep = _eval_cached(
            preset, "dev", compressor.pipeline, dev_cache, cand_w, cand_min, cand_prom
        )
        if rep.quality_score > best_report.quality_score + 1e-9:
            best_report = rep
            best_weights = cand_w
            best_min = round(cand_min, 3)
            best_prom = round(cand_prom, 3)

    # Phase 2: Local coordinate refinement around best point
    for k in names:
        for mult in (0.75, 1.35):
            cand_w = dict(best_weights)
            cand_w[k] = max(0.03, cand_w[k] * mult)
            cand_w = _normalize_weights(cand_w)
            rep = _eval_cached(
                preset, "dev", compressor.pipeline, dev_cache, cand_w, best_min, best_prom
            )
            if rep.quality_score > best_report.quality_score + 1e-9:
                best_report = rep
                best_weights = cand_w

    baseline_test = (
        _eval_cached(
            preset, "test", compressor.pipeline, test_cache, base_weights, base_min, base_prom
        )
        if test_cache
        else None
    )
    tuned_test = (
        _eval_cached(
            preset, "test", compressor.pipeline, test_cache, best_weights, best_min, best_prom
        )
        if test_cache
        else None
    )

    return TuneResult(
        preset=preset,
        best_weights=best_weights,
        best_min_score=best_min,
        best_prominence=best_prom,
        baseline_dev=baseline_dev,
        tuned_dev=best_report,
        baseline_test=baseline_test,
        tuned_test=tuned_test,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.tune",
        description="Tune Bonsai scorer weights/thresholds on dev split and verify on test.",
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--preset",
        choices=tuple(PRESET_TO_MODE.keys()),
        default="tools_only",
        help="Preset to tune",
    )
    parser.add_argument(
        "--language",
        choices=("en", "ru", "zh"),
        default=None,
        help="Optional language filter (en, ru, zh)",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Optional custom JSONL trace file",
    )
    parser.add_argument("--trials", type=int, default=40, help="Number of random trials")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--models-dir", default=None, help="Local models directory")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force local_files_only=True (air-gapped mode)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    compressor = TraceCompressor.from_config(
        args.config,
        preset=args.preset,
        models_dir=args.models_dir,
        local_files_only=True if args.offline else None,
    )
    target_mode = PRESET_TO_MODE.get(args.preset, args.preset)
    if args.dataset:
        all_custom = [
            t
            for t in load_jsonl_traces(args.dataset)
            if t.mode == target_mode
            and (args.language is None or t.language == args.language)
        ]
        dev = [t for t in all_custom if t.split == "dev"]
        test = [t for t in all_custom if t.split == "test"]
    else:
        dev = get_benchmark_traces(
            split="dev", mode=target_mode, language=args.language
        )
        test = get_benchmark_traces(
            split="test", mode=target_mode, language=args.language
        )

    result = tune_preset(
        compressor,
        preset=args.preset,
        dev_traces=dev,
        test_traces=test,
        trials=args.trials,
        seed=args.seed,
    )
    print(f"=== Tuning {result.preset} ({args.trials} trials, dev={len(dev)}, test={len(test)}) ===")
    print(
        f"DEV  Score: {result.baseline_dev.quality_score:.2f} -> {result.tuned_dev.quality_score:.2f} "
        f"(recall {result.baseline_dev.group_recall:.2f}->{result.tuned_dev.group_recall:.2f}, "
        f"noise {result.baseline_dev.noise_rate:.2f}->{result.tuned_dev.noise_rate:.2f})"
    )
    if result.baseline_test and result.tuned_test:
        print(
            f"TEST Score: {result.baseline_test.quality_score:.2f} -> {result.tuned_test.quality_score:.2f} "
            f"(recall {result.baseline_test.group_recall:.2f}->{result.tuned_test.group_recall:.2f}, "
            f"noise {result.baseline_test.noise_rate:.2f}->{result.tuned_test.noise_rate:.2f})"
        )
    print("\nSuggested pipeline thresholds:")
    print(f"  min_score: {result.best_min_score}")
    print(f"  prominence: {result.best_prominence}")
    print("Suggested scorer weights:")
    for name, w in result.best_weights.items():
        print(f"  {name}: {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
