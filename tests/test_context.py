"""Unit tests for TraceContext lazy caching and shared embedding reuse."""

from __future__ import annotations

from trace_compressor import (
    GraphCentralityScorer,
    SemanticBoundaryScorer,
    TraceContext,
    TraceDocument,
)

from .conftest import MockEmbedder


def test_trace_context_get_or_compute_and_falsy_values() -> None:
    doc = TraceDocument.from_steps(["Step 1.", "Step 2."])
    ctx = TraceContext(doc)

    calls = 0

    def compute_zero() -> int:
        nonlocal calls
        calls += 1
        return 0

    assert ctx.get_or_compute("zero", compute_zero) == 0
    assert ctx.get_or_compute("zero", compute_zero) == 0
    assert calls == 1
    assert ctx.has("zero")
    assert "zero" in ctx.cached_keys()

    empty_list_calls = 0

    def compute_empty() -> list[str]:
        nonlocal empty_list_calls
        empty_list_calls += 1
        return []

    assert ctx.get_or_compute("empty", compute_empty) == []
    assert ctx.get_or_compute("empty", compute_empty) == []
    assert empty_list_calls == 1

    ctx.invalidate("zero")
    assert not ctx.has("zero")
    assert ctx.has("empty")

    ctx.invalidate()
    assert ctx.cached_keys() == []


def test_shared_embedding_cache_across_semantic_and_graph_scorers(
    mock_embedder: MockEmbedder,
) -> None:
    doc = TraceDocument.from_steps(
        [
            "[topic_a] Inspecting SQL queries.",
            "[topic_a] Checking table indexes.",
            "[topic_b] Switching to Redis cache.",
            "[topic_b] Measuring cache hit rate.",
        ]
    )
    ctx = TraceContext(doc)

    sem = SemanticBoundaryScorer(embedder=mock_embedder)
    graph = GraphCentralityScorer(embedder=mock_embedder)

    sem_scores = sem.score(ctx)
    graph_scores = graph.score(ctx)

    assert len(sem_scores) == 4
    assert len(graph_scores) == 4
    assert mock_embedder.call_count == 1
