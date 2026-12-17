"""Unit tests for offline/air-gapped model loading, Block C presets, and benchmarks."""

from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks import evaluate_presets, get_benchmark_traces, tune_preset
from benchmarks.evaluate import evaluate_trace, summarize_results
from trace_compressor import (
    DataFlowScorer,
    GraphCentralityScorer,
    LoopAndPivotScorer,
    NLIDecisionScorer,
    OutputNoveltyScorer,
    PhaseTransitionScorer,
    SemanticBoundaryScorer,
    StructuralShiftScorer,
    TraceCompressor,
    is_offline_mode,
    resolve_model_source,
    safe_model_dirname,
)
from trace_compressor.models import ENV_MODELS_DIR, ENV_OFFLINE, collect_config_models
from trace_compressor.models import main as models_cli_main

from .conftest import MockEmbedder

REPO_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"


def test_resolve_model_source_and_offline_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert safe_model_dirname("cointegrated/rubert-tiny2") == "cointegrated--rubert-tiny2"

    # 1. Direct local folder path
    direct = tmp_path / "custom_encoder"
    direct.mkdir()
    src, offline = resolve_model_source(str(direct))
    assert src == str(direct.resolve())
    assert offline is True

    # 2. models_dir / org--repo, org/repo, and repo leaf layouts
    models_root = tmp_path / "local_models"
    (models_root / "org--m1").mkdir(parents=True)
    (models_root / "org" / "m2").mkdir(parents=True)
    (models_root / "m3").mkdir(parents=True)

    assert resolve_model_source("org/m1", models_dir=models_root) == (
        str((models_root / "org--m1").resolve()),
        True,
    )
    assert resolve_model_source("org/m2", models_dir=models_root) == (
        str((models_root / "org" / "m2").resolve()),
        True,
    )
    assert resolve_model_source("org/m3", models_dir=models_root) == (
        str((models_root / "m3").resolve()),
        True,
    )

    # 3. Environment variable lookup
    monkeypatch.setenv(ENV_MODELS_DIR, str(models_root))
    monkeypatch.setenv(ENV_OFFLINE, "1")
    assert is_offline_mode() is True
    assert resolve_model_source("org/m1")[0] == str((models_root / "org--m1").resolve())

    # 4. Missing explicit filesystem path in offline mode fails with clear error
    missing_path = str(tmp_path / "does_not_exist")
    with pytest.raises(FileNotFoundError):
        resolve_model_source(missing_path, local_files_only=True)


def test_collect_config_models_and_cli_list(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    specs = collect_config_models(REPO_CONFIG, presets=["fast", "hybrid_accurate"])
    model_names = {m for m, _ in specs}
    assert "intfloat/multilingual-e5-small" in model_names
    assert ("MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", "nli") in specs

    models_root = tmp_path / "airgap"
    (models_root / "intfloat--multilingual-e5-small").mkdir(parents=True)
    rc = models_cli_main(
        [
            "list",
            "--config",
            str(REPO_CONFIG),
            "--presets",
            "fast",
            "--models-dir",
            str(models_root),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "intfloat/multilingual-e5-small" in out
    assert "LOCAL" in out


def test_from_config_propagates_models_dir_and_loads_block_c_presets(
    tmp_path: Path,
) -> None:
    models_root = tmp_path / "weights"
    models_root.mkdir()

    # Load fast, code, and hybrid_accurate without triggering any network download
    code_comp = TraceCompressor.from_config(
        REPO_CONFIG,
        preset="code",
        models_dir=models_root,
        local_files_only=True,
    )
    assert code_comp.scorer_names == [
        "semantic_boundary",
        "graph_centrality",
        "structural_shift",
        "phase_transition",
        "data_flow",
        "output_novelty",
        "loop_and_pivot",
    ]
    sem = code_comp.get_scorer("semantic_boundary")
    graph = code_comp.get_scorer("graph_centrality")
    assert isinstance(sem, SemanticBoundaryScorer)
    assert isinstance(graph, GraphCentralityScorer)
    assert sem.models_dir == str(models_root)
    assert sem.local_files_only is True
    assert graph.models_dir == str(models_root)
    assert graph.local_files_only is True

    hyb_acc = TraceCompressor.from_config(
        REPO_CONFIG,
        preset="hybrid_accurate",
        models_dir=models_root,
        local_files_only=True,
    )
    assert "nli_decision" in hyb_acc.scorer_names
    nli = hyb_acc.get_scorer("nli_decision")
    assert isinstance(nli, NLIDecisionScorer)
    assert nli.models_dir == str(models_root)
    assert nli.local_files_only is True


def test_offline_benchmarks_evaluate_and_tune_smoke() -> None:
    emb = MockEmbedder()

    hyb_comp = TraceCompressor(
        scorers=[
            (SemanticBoundaryScorer(embedder=emb, final_step_novelty_weight=0.85), 0.22),
            (GraphCentralityScorer(embedder=emb, backward_bias=1.15), 0.15),
            (StructuralShiftScorer(specificity_weight=0.35), 0.15),
            (PhaseTransitionScorer(entry_score=0.25, terminal_action_boost=0.65), 0.14),
            (DataFlowScorer(), 0.12),
            (OutputNoveltyScorer(), 0.10),
            (LoopAndPivotScorer(), 0.12),
        ],
        peak_distance=2,
        min_score=0.55,
        prominence=0.06,
        modality_aware_peaks=True,
        error_step_penalty=0.35,
        protect_distinct_tool_targets=True,
        dedup_similarity_threshold=0.86,
        tool_dedup_similarity_threshold=0.87,
        min_peaks=2,
        min_peak_score_floor=0.25,
    )
    for mode in ("fast", "tools_only", "hybrid"):
        all_m = get_benchmark_traces(mode=mode)  # type: ignore[arg-type]
        dev_m = get_benchmark_traces(split="dev", mode=mode)  # type: ignore[arg-type]
        test_m = get_benchmark_traces(split="test", mode=mode)  # type: ignore[arg-type]
        assert len(all_m) >= 10
        assert len(dev_m) >= 5
        assert len(test_m) >= 5
        assert {tr.language for tr in all_m} == {"en", "ru", "zh"}

    dev_hyb = get_benchmark_traces(split="dev", mode="hybrid")
    test_hyb = get_benchmark_traces(split="test", mode="hybrid")
    assert len(dev_hyb) == 6
    assert len(test_hyb) == 6

    evals = [evaluate_trace(hyb_comp, tr, embedder=emb) for tr in dev_hyb]
    summary = summarize_results("hybrid_mock", "dev", evals)
    assert 0.0 <= summary.quality_score <= 100.0
    assert summary.err_rate == 0.0

    tuned = tune_preset(
        hyb_comp,
        preset="hybrid_mock",
        dev_traces=dev_hyb,
        test_traces=test_hyb,
        trials=8,
        seed=7,
    )
    assert tuned.tuned_dev.quality_score >= tuned.baseline_dev.quality_score
    assert tuned.tuned_test is not None
    assert abs(sum(tuned.best_weights.values()) - 1.0) < 0.02

    # Ensure evaluate_presets gracefully handles missing traces for unused mode
    assert evaluate_presets(REPO_CONFIG, presets=(), split="all") == []
