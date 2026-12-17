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


def test_pipeline_semantic_deduplication() -> None:
    pipeline = DecisionPipeline(
        peak_distance=2,
        min_score=0.5,
        prominence=0.05,
        dedup_similarity_threshold=0.88,
    )
    scores = np.array([0.80, 0.10, 0.90, 0.10, 0.85, 0.10, 0.70])
    # Steps 0 and 4 share near-identical embeddings; step 2 is orthogonal; step 6 is orthogonal
    embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.99, 0.10, 0.0],  # cos with step 0 = ~0.995; lower score than 0? no, higher (0.85 > 0.80)
            [0.5, 0.5, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    peaks = pipeline.select_peaks(scores, embeddings=embs)
    # Step 4 (0.85) beats step 0 (0.80) within same semantic cluster; 2 and 6 stay
    assert peaks.tolist() == [2, 4, 6]


def test_pipeline_error_step_penalty() -> None:
    pipeline = DecisionPipeline(
        peak_distance=2,
        min_score=0.5,
        error_step_penalty=0.35,
    )
    raw = {"mock": np.array([0.1, 1.0, 0.2, 0.8])}
    _, combined = pipeline.aggregate(
        raw,
        {"mock": 1.0},
        step_statuses=["ok", "error", "ok", "ok"],
    )
    assert combined[1] == pytest.approx(0.35)
    assert combined[3] > 0.7
    peaks = pipeline.select_peaks(combined)
    assert 1 not in peaks.tolist()
    assert 3 in peaks.tolist()


def test_pipeline_min_peaks_fallback_respects_floor_and_dedup() -> None:
    pipeline = DecisionPipeline(
        peak_distance=2,
        min_score=0.70,
        prominence=0.06,
        dedup_similarity_threshold=0.88,
        min_peaks=3,
        min_peak_score_floor=0.20,
    )
    # Only index 6 exceeds min_score=0.70; 0 (0.40) and 3 (0.30) are above floor=0.20
    # Index 5 (0.35) is a duplicate of 6 by embedding & within peak_distance, index 2 (0.25) is dup of 0
    scores = np.array([0.40, 0.05, 0.25, 0.30, 0.05, 0.35, 1.0])
    embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.2, 0.2, 0.2],
            [1.0, 0.0, 0.0],  # duplicate of 0
            [0.0, 1.0, 0.0],
            [0.2, 0.2, 0.2],
            [0.0, 0.0, 1.0],  # within peak_distance=2 of index 6
            [0.0, 0.0, 1.0],
        ]
    )
    peaks = pipeline.select_peaks(scores, embeddings=embs)
    assert peaks.tolist() == [0, 3, 6]


def test_pipeline_tool_argument_aware_deduplication() -> None:
    pipeline = DecisionPipeline(
        peak_distance=2,
        min_score=0.5,
        prominence=0.05,
        dedup_similarity_threshold=0.86,
        tool_dedup_similarity_threshold=0.88,
        protect_distinct_tool_targets=True,
    )
    # Two browser_navigate calls to different paths (high semantic sim 0.99, distinct url target),
    # plus two duplicate empty browser_snapshot calls, plus two near-duplicate terminal grep calls.
    steps = [
        TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://shop.test/users"}),
        TraceStep(kind="tool_call", tool_name="browser_snapshot", tool_args={}),
        TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://shop.test/orders"}),
        TraceStep(kind="tool_call", tool_name="browser_snapshot", tool_args={}),
        TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "grep -rn foo src/api"}),
        TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "grep -rn foo src/api 2>/dev/null | head -20"}),
    ]
    from trace_compressor.pipeline import _extract_tool_dedup_signature

    spaced_steps = [
        steps[0],
        TraceStep(kind="tool_call", tool_name="noop", tool_args={}),
        steps[2],
        TraceStep(kind="tool_call", tool_name="noop", tool_args={}),
        steps[1],
        TraceStep(kind="tool_call", tool_name="noop", tool_args={}),
        steps[3],
        TraceStep(kind="tool_call", tool_name="noop", tool_args={}),
        steps[4],
        TraceStep(kind="tool_call", tool_name="noop", tool_args={}),
        steps[5],
    ]
    spaced_scores = np.array([0.85, 0.05, 0.90, 0.05, 0.70, 0.05, 0.65, 0.05, 0.80, 0.05, 0.75])
    embs = np.array(
        [
            [1.0, 0.05, 0.0],   # nav /users
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],    # nav /orders (cos with idx 0 > 0.99, distinct URL -> kept!)
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],    # snapshot {}
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],    # snapshot {} (no target -> deduped!)
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],    # terminal grep foo
            [0.0, 0.0, 0.0],
            [0.0, 0.05, 1.0],   # terminal grep foo | head -20 (cos > 0.99, no target key -> deduped!)
        ]
    )
    peaks = pipeline.select_peaks(
        spaced_scores,
        embeddings=embs,
        step_kinds=[s.kind for s in spaced_steps],
        tool_signatures=[_extract_tool_dedup_signature(s) for s in spaced_steps],
    )
    # idx 0 (/users) and idx 2 (/orders) BOTH survive; idx 6 (dup snapshot) and idx 10 (dup grep) are dropped
    assert peaks.tolist() == [0, 2, 4, 8]


def test_pipeline_modality_aware_peaks_preserves_adjacent_thought_and_tool() -> None:
    pipeline = DecisionPipeline(
        peak_distance=2,
        min_score=0.60,
        prominence=0.05,
        modality_aware_peaks=True,
    )
    step_kinds = ["thought", "tool_call", "thought", "tool_call", "thought", "tool_call"]
    # Step 4 (thought=1.0) and Step 5 (tool_call=0.80) are adjacent!
    # Also Step 0 (thought=0.85) and Step 1 (tool_call=0.75) are adjacent.
    scores = np.array([0.85, 0.75, 0.10, 0.15, 1.00, 0.80])
    peaks = pipeline.select_peaks(scores, step_kinds=step_kinds)
    assert peaks.tolist() == [0, 1, 4, 5]


def test_pipeline_adaptive_budget_min_and_max_ratio() -> None:
    # Enforce max_ratio cap: 10 steps * 0.30 -> max 3 peaks (keeps highest-scoring 3)
    capped = DecisionPipeline(
        peak_distance=2,
        min_score=0.50,
        prominence=0.05,
        max_ratio=0.30,
    )
    scores_many = np.array([0.70, 0.1, 0.95, 0.1, 0.65, 0.1, 0.85, 0.1, 0.90, 0.1])
    capped_peaks = capped.select_peaks(scores_many)
    assert capped_peaks.tolist() == [2, 6, 8]

    # Enforce min_ratio floor: 10 steps * 0.30 -> min 3 peaks even if only 1 exceeds min_score
    floored = DecisionPipeline(
        peak_distance=2,
        min_score=0.80,
        prominence=0.05,
        min_ratio=0.30,
        min_peak_score_floor=0.25,
    )
    scores_sparse = np.array([0.35, 0.05, 0.90, 0.05, 0.30, 0.05, 0.50, 0.05, 0.20, 0.05])
    floored_peaks = floored.select_peaks(scores_sparse)
    assert floored_peaks.tolist() == [0, 2, 6]
