"""Unit tests for YAML configuration loading and custom scorer registration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from trace_compressor import (
    BaseScorer,
    GraphCentralityScorer,
    NLIDecisionScorer,
    SemanticBoundaryScorer,
    StructuralShiftScorer,
    TraceCompressor,
    TraceContext,
    register_scorer,
)

REPO_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"


def test_from_config_fast_and_accurate_presets() -> None:
    fast = TraceCompressor.from_config(REPO_CONFIG, preset="fast")
    assert fast.scorer_names == [
        "semantic_boundary",
        "graph_centrality",
        "structural_shift",
    ]
    assert isinstance(fast.get_scorer("semantic_boundary"), SemanticBoundaryScorer)
    assert isinstance(fast.get_scorer("graph_centrality"), GraphCentralityScorer)
    assert isinstance(fast.get_scorer("structural_shift"), StructuralShiftScorer)
    assert fast.pipeline.peak_distance == 2
    assert fast.pipeline.min_score == pytest.approx(0.55)

    accurate = TraceCompressor.from_config(REPO_CONFIG, preset="accurate")
    assert accurate.scorer_names == [
        "semantic_boundary",
        "graph_centrality",
        "nli_decision",
        "structural_shift",
    ]
    nli = accurate.get_scorer("nli_decision")
    assert isinstance(nli, NLIDecisionScorer)
    assert nli.model_name == "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"


def test_custom_registered_scorer_via_config_dict() -> None:
    @register_scorer
    class _CustomTestScorer(BaseScorer):
        name = "custom_test_echo"

        def __init__(self, scale: float = 1.0) -> None:
            self.scale = scale

        def score(self, ctx: TraceContext) -> np.ndarray:
            return np.arange(ctx.num_steps, dtype=np.float64) * self.scale

    compressor = TraceCompressor.from_dict(
        {
            "pipeline": {"peak_distance": 1, "min_score": 0.5},
            "scorers": [
                {"name": "custom_test_echo", "weight": 1.0, "params": {"scale": 2.0}},
                {"name": "structural_shift", "weight": 0.5, "enabled": False},
            ],
        }
    )
    assert compressor.scorer_names == ["custom_test_echo"]
    result = compressor.compress(["Step 0.", "Step 1.", "Step 2."])
    assert result.decision_points[-1].step_index == 2


def test_invalid_preset_and_unknown_scorer_errors() -> None:
    with pytest.raises(KeyError):
        TraceCompressor.from_config(REPO_CONFIG, preset="nonexistent")

    with pytest.raises(KeyError):
        TraceCompressor.from_dict(
            {"scorers": [{"name": "missing_plugin", "weight": 1.0}]}
        )
