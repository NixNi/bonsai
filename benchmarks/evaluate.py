"""Evaluation runner and CLI for Bonsai benchmark traces."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Literal

from trace_compressor import TraceCompressor
from trace_compressor.embeddings import l2_normalize_rows
from trace_compressor.pipeline import _extract_tool_dedup_signature

from .dataset import BenchmarkTrace, get_benchmark_traces, load_jsonl_traces

PRESET_TO_MODE: dict[str, Literal["fast", "tools_only", "hybrid"]] = {
    "fast": "fast",
    "accurate": "fast",
    "tools_only": "tools_only",
    "hybrid": "hybrid",
    "code": "hybrid",
    "hybrid_accurate": "hybrid",
}


@dataclass(frozen=True)
class TraceEvalResult:
    """Evaluation metrics for a single benchmark trace."""

    id: str
    split: str
    mode: str
    domain: str
    total_steps: int
    selected_steps: int
    compression_ratio: float
    latency_ms: float
    group_hits: int
    total_groups: int
    group_recall: float
    noise_hits: int
    noise_rate: float
    err_dps: int
    real_dup_pairs: int
    missed_terminal: bool
    dp_thoughts: int
    dp_tools: int
    selected_indices: tuple[int, ...]
    language: str = "en"


@dataclass(frozen=True)
class PresetBenchmarkReport:
    """Aggregated evaluation summary for a preset or TraceCompressor configuration."""

    preset: str
    split: str
    num_traces: int
    total_input_steps: int
    total_selected_steps: int
    avg_ratio: float
    avg_latency_ms: float
    group_recall: float
    noise_rate: float
    err_rate: float
    real_dup_rate: float
    missed_terminal_rate: float
    dp_thoughts: int
    dp_tools: int
    quality_score: float
    per_trace: tuple[TraceEvalResult, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["per_trace"] = [asdict(t) for t in self.per_trace]
        return payload


def _find_embedder(compressor: TraceCompressor) -> Any | None:
    for scorer, _ in compressor.scorers:
        emb = getattr(scorer, "embedder", None)
        if emb is not None:
            return emb
    return None


def _has_terminal_action(trace: BenchmarkTrace) -> int | None:
    last_idx: int | None = None
    for idx, st in enumerate(trace.document.steps):
        if st.kind != "thought" and st.tool_name:
            low = st.tool_name.lower()
            if any(tok in low for tok in ("edit", "patch", "write", "submit")):
                last_idx = idx
    return last_idx


def evaluate_trace(
    compressor: TraceCompressor,
    trace: BenchmarkTrace,
    *,
    embedder: Any | None = None,
) -> TraceEvalResult:
    """Run ``compressor`` on a single :class:`BenchmarkTrace` and score metrics."""
    t0 = time.perf_counter()
    res = compressor.compress(trace.document)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    selected_indices = tuple(dp.step_index for dp in res.decision_points)
    selected_set = set(selected_indices)

    group_hits = sum(
        1 for grp in trace.must_keep_groups if any(idx in selected_set for idx in grp)
    )
    total_groups = len(trace.must_keep_groups)
    group_recall = float(group_hits) / float(total_groups) if total_groups > 0 else 1.0

    noise_hits = len(selected_set & trace.must_avoid)
    noise_rate = (
        float(noise_hits) / float(len(selected_set)) if selected_set else 0.0
    )

    err_dps = sum(1 for dp in res.decision_points if dp.status == "error")

    real_dup_pairs = 0
    dup_threshold = (
        compressor.pipeline.dedup_similarity_threshold
        if compressor.pipeline.dedup_similarity_threshold is not None
        else 0.94
    )
    active_embedder = embedder or _find_embedder(compressor)
    if active_embedder is not None and len(res.decision_points) >= 2:
        embs = l2_normalize_rows(
            active_embedder.encode([dp.text for dp in res.decision_points])
        )
        sim_mat = embs @ embs.T
        sigs = [
            _extract_tool_dedup_signature(trace.document.steps[dp.step_index])
            for dp in res.decision_points
        ]
        for i in range(len(res.decision_points)):
            for j in range(i + 1, len(res.decision_points)):
                if float(sim_mat[i, j]) >= dup_threshold:
                    sa, sb = sigs[i], sigs[j]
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

    term_idx = _has_terminal_action(trace)
    missed_terminal = term_idx is not None and term_idx not in selected_set

    dp_thoughts = sum(1 for dp in res.decision_points if dp.kind == "thought")
    dp_tools = sum(1 for dp in res.decision_points if dp.kind != "thought")

    return TraceEvalResult(
        id=trace.id,
        split=trace.split,
        mode=trace.mode,
        domain=trace.domain,
        language=trace.language,
        total_steps=res.total_steps,
        selected_steps=len(res.decision_points),
        compression_ratio=float(res.compression_ratio),
        latency_ms=float(latency_ms),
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
        selected_indices=selected_indices,
    )


def summarize_results(
    preset: str,
    split: str,
    results: Sequence[TraceEvalResult],
) -> PresetBenchmarkReport:
    """Aggregate per-trace evaluation metrics into a composite benchmark report."""
    n = len(results)
    if n == 0:
        raise ValueError("Cannot summarize zero trace evaluation results")

    total_in = sum(r.total_steps for r in results)
    total_sel = sum(r.selected_steps for r in results)
    avg_ratio = sum(r.compression_ratio for r in results) / float(n)
    avg_ms = sum(r.latency_ms for r in results) / float(n)

    total_groups = sum(r.total_groups for r in results)
    total_hits = sum(r.group_hits for r in results)
    group_recall = (
        float(total_hits) / float(total_groups) if total_groups > 0 else 1.0
    )

    total_noise = sum(r.noise_hits for r in results)
    noise_rate = float(total_noise) / float(total_sel) if total_sel > 0 else 0.0

    total_err = sum(r.err_dps for r in results)
    err_rate = float(total_err) / float(total_sel) if total_sel > 0 else 0.0

    total_real_dups = sum(r.real_dup_pairs for r in results)
    real_dup_rate = (
        min(1.0, float(total_real_dups) / float(total_sel)) if total_sel > 0 else 0.0
    )

    missed_term = sum(1 for r in results if r.missed_terminal)
    missed_terminal_rate = float(missed_term) / float(n)

    dp_thoughts = sum(r.dp_thoughts for r in results)
    dp_tools = sum(r.dp_tools for r in results)

    quality = 100.0 * max(
        0.0,
        0.55 * group_recall
        + 0.20 * (1.0 - noise_rate)
        + 0.15 * (1.0 - real_dup_rate)
        + 0.10 * (1.0 - err_rate),
    )

    return PresetBenchmarkReport(
        preset=preset,
        split=split,
        num_traces=n,
        total_input_steps=total_in,
        total_selected_steps=total_sel,
        avg_ratio=avg_ratio,
        avg_latency_ms=avg_ms,
        group_recall=group_recall,
        noise_rate=noise_rate,
        err_rate=err_rate,
        real_dup_rate=real_dup_rate,
        missed_terminal_rate=missed_terminal_rate,
        dp_thoughts=dp_thoughts,
        dp_tools=dp_tools,
        quality_score=quality,
        per_trace=tuple(results),
    )


def evaluate_presets(
    config_path: str | Path = "config.yaml",
    presets: Sequence[str] = ("fast", "tools_only", "hybrid"),
    split: Literal["dev", "test", "all"] = "all",
    *,
    language: Literal["en", "ru", "zh"] | None = None,
    traces: Sequence[BenchmarkTrace] | None = None,
    models_dir: str | Path | None = None,
    local_files_only: bool | None = None,
) -> list[PresetBenchmarkReport]:
    """Evaluate one or more presets from ``config_path`` on offline benchmark traces."""
    all_traces = (
        list(traces)
        if traces is not None
        else get_benchmark_traces(split=split, language=language)
    )
    if language is not None and traces is not None:
        all_traces = [t for t in all_traces if t.language == language]

    reports: list[PresetBenchmarkReport] = []

    for preset in presets:
        target_mode = PRESET_TO_MODE.get(preset, preset)
        subset = [t for t in all_traces if t.mode == target_mode]
        if not subset:
            continue
        compressor = TraceCompressor.from_config(
            config_path,
            preset=preset,
            models_dir=models_dir,
            local_files_only=local_files_only,
        )
        embedder = _find_embedder(compressor)
        evals = [evaluate_trace(compressor, tr, embedder=embedder) for tr in subset]
        reports.append(summarize_results(preset, split, evals))

    return reports


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.evaluate",
        description="Evaluate Bonsai presets on offline benchmark traces.",
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--split",
        choices=("dev", "test", "all"),
        default="all",
        help="Dataset split to evaluate",
    )
    parser.add_argument(
        "--presets",
        nargs="+",
        default=["fast", "tools_only", "hybrid"],
        help="Presets to evaluate",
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
    parser.add_argument("--models-dir", default=None, help="Local models directory")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force local_files_only=True (air-gapped mode)",
    )
    parser.add_argument("--json-out", default=None, help="Optional JSON report path")
    args = parser.parse_args(list(argv) if argv is not None else None)

    custom_traces: list[BenchmarkTrace] | None = None
    if args.dataset:
        custom_traces = load_jsonl_traces(args.dataset)
        if args.split != "all":
            custom_traces = [t for t in custom_traces if t.split == args.split]

    reports = evaluate_presets(
        args.config,
        presets=args.presets,
        split=args.split,
        language=args.language,
        traces=custom_traces,
        models_dir=args.models_dir,
        local_files_only=True if args.offline else None,
    )

    print(
        f"{'Preset':14s} | {'N':2s} | {'Sel/In':9s} | {'Ratio':6s} | "
        f"{'Recall':6s} | {'Noise':6s} | {'Err':5s} | {'Dup':5s} | {'Score':6s} | {'Latency':8s}"
    )
    print("-" * 94)
    for rep in reports:
        print(
            f"{rep.preset:14s} | {rep.num_traces:2d} | "
            f"{rep.total_selected_steps:3d}/{rep.total_input_steps:<5d} | "
            f"{rep.avg_ratio:6.3f} | {rep.group_recall:6.3f} | "
            f"{rep.noise_rate:6.3f} | {rep.err_rate:5.3f} | {rep.real_dup_rate:5.3f} | "
            f"{rep.quality_score:6.2f} | {rep.avg_latency_ms:6.1f}ms"
        )

    multi_lang = any(len({t.language for t in rep.per_trace}) > 1 for rep in reports)
    if multi_lang:
        print("\nBy language:")
        print(
            f"{'Preset':14s} | {'Lang':4s} | {'N':2s} | {'Recall':6s} | "
            f"{'Noise':6s} | {'Err':5s} | {'Dup':5s} | {'Score':6s}"
        )
        print("-" * 70)
        for rep in reports:
            for lang in ("en", "ru", "zh"):
                subset = [t for t in rep.per_trace if t.language == lang]
                if not subset:
                    continue
                sub_rep = summarize_results(rep.preset, rep.split, subset)
                print(
                    f"{rep.preset:14s} | {lang:4s} | {sub_rep.num_traces:2d} | "
                    f"{sub_rep.group_recall:6.3f} | {sub_rep.noise_rate:6.3f} | "
                    f"{sub_rep.err_rate:5.3f} | {sub_rep.real_dup_rate:5.3f} | "
                    f"{sub_rep.quality_score:6.2f}"
                )

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps([r.to_dict() for r in reports], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
