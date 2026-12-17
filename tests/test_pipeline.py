"""Unit tests for DecisionPipeline and TraceCompressor."""

from __future__ import annotations

import numpy as np
import pytest

from trace_compressor import (
    BaseScorer,
    DecisionPipeline,
    GraphCentralityScorer,
    NLIDecisionScorer,
    SemanticBoundaryScorer,
    StructuralShiftScorer,
    TraceCompressor,
    TraceContext,
    TraceDocument,
    TraceStep,
    normalize_scores,
)

from .conftest import MockEmbedder, MockNLIPredictor


class _FixedScorer(BaseScorer):
    def __init__(self, name: str, values: list[float]) -> None:
        self.name = name
        self._values = np.asarray(values, dtype=np.float64)

    def score(self, ctx: TraceContext) -> np.ndarray:
        return self._values[: ctx.num_steps]


def test_normalize_scores_minmax_zscore_and_constant() -> None:
    arr = np.array([2.0, 4.0, 6.0])
    mm = normalize_scores(arr, method="minmax")
    assert np.allclose(mm, [0.0, 0.5, 1.0])

    zs = normalize_scores(arr, method="zscore")
    assert zs[0] < 0.5 < zs[2]
    assert np.isclose(zs[1], 0.5)

    const = np.array([3.5, 3.5, 3.5])
    assert np.allclose(normalize_scores(const, "minmax"), [0.0, 0.0, 0.0])
    assert np.allclose(normalize_scores(const, "zscore"), [0.0, 0.0, 0.0])
    assert normalize_scores(np.empty(0), "minmax").shape == (0,)


def test_decision_pipeline_peak_distance_min_score_and_edges() -> None:
    pipeline = DecisionPipeline(
        peak_distance=3,
        min_score=0.6,
        prominence=0.1,
        include_edges=True,
    )
    scores = np.array([0.85, 0.80, 0.30, 0.90, 0.88, 0.20, 0.75])
    peaks = pipeline.select_peaks(scores)
    # 0.80 (idx 1) suppressed by idx 0; 0.88 (idx 4) suppressed by idx 3; edge 6 kept
    assert peaks.tolist() == [0, 3, 6]

    no_edges = DecisionPipeline(
        peak_distance=3,
        min_score=0.6,
        prominence=0.1,
        include_edges=False,
    )
    assert no_edges.select_peaks(scores).tolist() == [3]


def test_compressor_input_variants_and_metadata_roundtrip(
    mock_embedder: MockEmbedder,
) -> None:
    compressor = TraceCompressor(
        scorers=[
            (SemanticBoundaryScorer(embedder=mock_embedder), 0.5),
            (GraphCentralityScorer(embedder=mock_embedder), 0.3),
            (StructuralShiftScorer(), 0.2),
        ],
        peak_distance=2,
        min_score=0.4,
    )

    raw = (
        "[topic_a] First we examine the SQL table layout?\n"
        "[topic_a] Maybe indexes are missing on user_id...\n"
        "[topic_b] Switch to composite index!\n"
        "[topic_b] Benchmark confirms 10x speedup."
    )
    res_str = compressor.compress(raw)
    assert res_str.total_steps == 4
    assert 0.0 < res_str.compression_ratio <= 1.0
    assert mock_embedder.call_count == 1

    steps = [
        TraceStep(text="[topic_a] Check SQL layout?", id="id-0", metadata={"phase": "explore"}),
        TraceStep(text="[topic_a] Missing index maybe?", id="id-1", metadata={"phase": "explore"}),
        TraceStep(text="[topic_b] Add composite index.", id="id-2", metadata={"phase": "decide"}),
        TraceStep(text="[topic_b] Verified 10x faster.", id="id-3", metadata={"phase": "verify"}),
    ]
    res_doc = compressor.compress(TraceDocument(steps=steps))
    assert res_doc.total_steps == 4
    assert len(res_doc.decision_points) >= 1
    for dp in res_doc.decision_points:
        assert dp.id == f"id-{dp.step_index}"
        assert dp.metadata == steps[dp.step_index].metadata

    res_list = compressor.compress([s.text for s in steps])
    assert res_list.total_steps == 4
    assert np.allclose(res_list.combined_scores, res_doc.combined_scores)


def test_dynamic_add_remove_and_weight_management(
    mock_embedder: MockEmbedder,
    mock_nli_predictor: MockNLIPredictor,
) -> None:
    compressor = TraceCompressor(
        scorers=[
            (SemanticBoundaryScorer(embedder=mock_embedder), 0.6),
            (StructuralShiftScorer(), 0.4),
        ],
        min_score=0.5,
    )
    assert compressor.scorer_names == ["semantic_boundary", "structural_shift"]

    nli = NLIDecisionScorer(predictor=mock_nli_predictor)
    compressor.add_scorer(nli, weight=0.5)
    assert "nli_decision" in compressor.scorer_names

    with pytest.raises(ValueError):
        compressor.add_scorer(nli, weight=0.5)

    compressor.set_weight("nli_decision", 0.8)
    removed = compressor.remove_scorer("nli_decision")
    assert removed is nli
    assert "nli_decision" not in compressor.scorer_names

    with pytest.raises(KeyError):
        compressor.remove_scorer("nli_decision")


def test_empty_and_single_step_compression() -> None:
    compressor = TraceCompressor(
        scorers=[(_FixedScorer("fixed", [0.9]), 1.0)],
        min_score=0.5,
    )
    empty_res = compressor.compress("")
    assert empty_res.total_steps == 0
    assert empty_res.decision_points == []
    assert empty_res.compression_ratio == 0.0

    single_res = compressor.compress(["Single decision."])
    assert single_res.total_steps == 1
    assert len(single_res.decision_points) == 1
    assert single_res.decision_points[0].step_index == 0
