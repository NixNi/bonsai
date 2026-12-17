"""Modular local library for compressing LLM reasoning and tool traces into Decision Points."""

from .context import TraceContext
from .embeddings import EmbedderProtocol, SentenceTransformerEmbedder
from .models import (
    download_model,
    download_preset_models,
    is_offline_mode,
    resolve_model_source,
    safe_model_dirname,
)
from .pipeline import DecisionPipeline, TraceCompressor, normalize_scores
from .scorers import (
    SCORER_REGISTRY,
    BaseScorer,
    DataFlowScorer,
    GraphCentralityScorer,
    LoopAndPivotScorer,
    NLIDecisionScorer,
    OutputNoveltyScorer,
    PhaseTransitionScorer,
    SemanticBoundaryScorer,
    StructuralShiftScorer,
    create_scorer,
    register_scorer,
)
from .splitter import split_trace_text
from .types import (
    CompressionResult,
    DecisionPoint,
    StepKind,
    StepStatus,
    TraceDocument,
    TraceStep,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "StepKind",
    "StepStatus",
    "TraceStep",
    "TraceDocument",
    "DecisionPoint",
    "CompressionResult",
    "TraceContext",
    "BaseScorer",
    "SCORER_REGISTRY",
    "register_scorer",
    "create_scorer",
    "SemanticBoundaryScorer",
    "GraphCentralityScorer",
    "NLIDecisionScorer",
    "StructuralShiftScorer",
    "PhaseTransitionScorer",
    "DataFlowScorer",
    "OutputNoveltyScorer",
    "LoopAndPivotScorer",
    "DecisionPipeline",
    "TraceCompressor",
    "normalize_scores",
    "split_trace_text",
    "EmbedderProtocol",
    "SentenceTransformerEmbedder",
    "download_model",
    "download_preset_models",
    "is_offline_mode",
    "resolve_model_source",
    "safe_model_dirname",
]
