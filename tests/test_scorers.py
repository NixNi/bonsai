"""Unit tests for all four scorer plugins."""

from __future__ import annotations

import numpy as np
import pytest

from trace_compressor import (
    DataFlowScorer,
    GraphCentralityScorer,
    NLIDecisionScorer,
    OutputNoveltyScorer,
    SemanticBoundaryScorer,
    StructuralShiftScorer,
    TraceContext,
    TraceDocument,
    TraceStep,
)
from trace_compressor.scorers.nli import resolve_nli_label_indices

from .conftest import MockEmbedder, MockNLIPredictor


def test_semantic_boundary_scorer_peaks_at_topic_shift(
    mock_embedder: MockEmbedder,
) -> None:
    steps = [
        "[topic_a] Analyzing database schema.",
        "[topic_a] Checking foreign keys.",
        "[topic_a] Inspecting migration history.",
        "[topic_b] Pivoting to HTTP cache headers.",
        "[topic_b] Configuring ETag validation.",
        "[topic_b] Verifying CDN cache control.",
    ]
    ctx = TraceContext(TraceDocument.from_steps(steps))
    scorer = SemanticBoundaryScorer(embedder=mock_embedder, window_size=2)
    scores = scorer.score(ctx)

    assert scores.shape == (6,)
    assert scores[-1] == 0.0
    # Step 2 is immediately before the topic_a -> topic_b boundary at step 3
    assert int(np.argmax(scores)) == 2


def test_semantic_boundary_edge_cases(mock_embedder: MockEmbedder) -> None:
    scorer = SemanticBoundaryScorer(embedder=mock_embedder)
    assert scorer.score(TraceContext(TraceDocument.from_steps([]))).shape == (0,)
    single = scorer.score(TraceContext(TraceDocument.from_steps(["Only step."])))
    assert single.tolist() == [1.0]


def test_graph_centrality_scorer_highlights_central_summary(
    mock_embedder: MockEmbedder,
) -> None:
    steps = [
        "[topic_a] Checking memory allocation.",
        "[topic_b] Checking network latency.",
        "[topic_c] Checking disk I/O throughput.",
        "[hub] Overall system bottleneck combines memory, network, and disk I/O.",
    ]
    ctx = TraceContext(TraceDocument.from_steps(steps))
    scorer = GraphCentralityScorer(
        embedder=mock_embedder,
        similarity_threshold=0.1,
        continuous=True,
    )
    scores = scorer.score(ctx)

    assert scores.shape == (4,)
    assert pytest.approx(float(np.sum(scores)), rel=1e-5) == 1.0
    assert int(np.argmax(scores)) == 3


def test_structural_shift_scorer_without_keywords() -> None:
    steps = [
        (
            "Maybe we could try adjusting the batch size, or perhaps inspect the "
            "learning rate schedule, wait what about warmup?"
        ),
        (
            "Could it also be related to gradient clipping, or is the optimizer "
            "state corrupted somehow...?"
        ),
        "Use AdamW with warmup.",
    ]
    ctx = TraceContext(TraceDocument.from_steps(steps))
    scorer = StructuralShiftScorer(window_size=2, shift_weight=0.6)
    scores = scorer.score(ctx)

    assert scores.shape == (3,)
    # Step 2 transitions from long uncertain/interrogative prose to a crisp assertion
    assert int(np.argmax(scores)) == 2
    assert scores[2] > scores[0]
    assert scores[2] > scores[1]


def test_nli_decision_scorer_with_mock_and_label_resolution(
    mock_nli_predictor: MockNLIPredictor,
) -> None:
    steps = [
        "Exploring initial options.",
        "[PIVOT] Abandoning approach A in favor of B.",
        "Checking edge cases.",
        "[DECISION] Final architecture uses event sourcing.",
    ]
    ctx = TraceContext(TraceDocument.from_steps(steps))
    scorer = NLIDecisionScorer(predictor=mock_nli_predictor)

    first = scorer.score(ctx)
    second = scorer.score(ctx)

    assert mock_nli_predictor.call_count == 1  # cached in TraceContext
    assert np.allclose(first, second)
    assert first[3] == pytest.approx(0.92)
    assert first[1] == pytest.approx(0.85)
    assert first[0] < first[1] < first[3]

    entail_idx, contra_idx = resolve_nli_label_indices(
        {0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"}
    )
    assert (entail_idx, contra_idx) == (0, 2)

    entail_idx2, contra_idx2 = resolve_nli_label_indices(
        {0: "contradiction", 1: "neutral", 2: "entailment"}
    )
    assert (entail_idx2, contra_idx2) == (2, 0)


def test_semantic_boundary_final_step_novelty(mock_embedder: MockEmbedder) -> None:
    steps = [
        "[topic_a] Inspecting SQL queries.",
        "[topic_a] Checking query plans.",
        "[topic_a] Looking at indexes.",
        "[topic_b] Final decision: switch to Redis caching.",
    ]
    ctx = TraceContext(TraceDocument.from_steps(steps))
    default_scorer = SemanticBoundaryScorer(embedder=mock_embedder, window_size=2)
    assert default_scorer.score(ctx)[-1] == 0.0

    novelty_scorer = SemanticBoundaryScorer(
        embedder=mock_embedder,
        window_size=2,
        final_step_novelty_weight=0.70,
    )
    novelty_scores = novelty_scorer.score(ctx)
    assert novelty_scores[-1] > 0.2

    rep_steps = [
        "[topic_a] Inspecting SQL queries.",
        "[topic_a] Checking query plans.",
        "[topic_a] Looking at indexes.",
        "[topic_a] Still checking SQL queries.",
    ]
    rep_scores = novelty_scorer.score(TraceContext(TraceDocument.from_steps(rep_steps)))
    assert rep_scores[-1] < 0.1
    assert novelty_scores[-1] > rep_scores[-1]


def test_graph_centrality_backward_bias_favors_late_synthesis(
    mock_embedder: MockEmbedder,
) -> None:
    steps = [
        "[hub] Initial goal mentioning alpha and beta.",
        "[topic_a] Working on alpha.",
        "[topic_b] Working on beta.",
        "[hub] Final conclusion linking alpha and beta.",
    ]
    ctx = TraceContext(TraceDocument.from_steps(steps))
    scorer = GraphCentralityScorer(
        embedder=mock_embedder,
        similarity_threshold=0.1,
        continuous=True,
        backward_bias=1.6,
    )
    scores = scorer.score(ctx)
    assert pytest.approx(float(np.sum(scores)), rel=1e-5) == 1.0
    assert scores[-1] > scores[0]


def test_structural_shift_specificity_suppresses_meta_planning() -> None:
    lead = "Maybe we need to think about why CUDA runs out of memory?"
    meta_steps = [lead, "Let me make sure I explain this in a clear way."]
    tech_steps = [lead, "Use cuMemGetInfo for total free memory vs block fragmentation."]

    base_scorer = StructuralShiftScorer(window_size=2, shift_weight=0.6, specificity_weight=0.0)
    spec_scorer = StructuralShiftScorer(window_size=2, shift_weight=0.6, specificity_weight=0.5)

    meta_base = base_scorer.score(TraceContext(TraceDocument.from_steps(meta_steps)))
    tech_base = base_scorer.score(TraceContext(TraceDocument.from_steps(tech_steps)))
    meta_spec = spec_scorer.score(TraceContext(TraceDocument.from_steps(meta_steps)))
    tech_spec = spec_scorer.score(TraceContext(TraceDocument.from_steps(tech_steps)))

    assert tech_spec[1] > meta_spec[1]
    assert (tech_spec[1] - meta_spec[1]) > (tech_base[1] - meta_base[1])


def test_chinese_structural_and_dataflow_scorers() -> None:
    steps = [
        "是不是只是Redis内存不够了，或者网络抖动引起的呢？",
        "让我想想。",
        "关键结论：必须使用随机TTL与互斥锁避免缓存雪崩。",
    ]
    scorer = StructuralShiftScorer(window_size=2, shift_weight=0.6, specificity_weight=0.35)
    scores = scorer.score(TraceContext(TraceDocument.from_steps(steps)))
    assert scores[2] > scores[0]
    assert scores[2] > scores[1]
    assert scores[1] < 0.25

    tool_doc = TraceDocument(
        steps=[
            TraceStep(
                kind="tool_call",
                tool_name="grep_code",
                tool_args={"q": "库存扣减"},
                tool_output="在订单表发现扣减逻辑 services/inventory.py",
            ),
            TraceStep(
                kind="tool_call",
                tool_name="read_file",
                tool_args={"path": "services/cart.py"},
                tool_output="无关内容",
            ),
            TraceStep(
                kind="tool_call",
                tool_name="edit_file",
                tool_args={"path": "services/inventory.py", "note": "修复订单表锁"},
                tool_output="已更新库存逻辑",
            ),
        ]
    )
    tool_ctx = TraceContext(tool_doc)
    df_scores = DataFlowScorer().score(tool_ctx)
    nov_scores = OutputNoveltyScorer().score(tool_ctx)
    assert df_scores[0] > df_scores[1]
    assert nov_scores[0] > 0.0
    assert nov_scores[2] > 0.0
