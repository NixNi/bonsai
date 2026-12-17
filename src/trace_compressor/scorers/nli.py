"""Optional zero-shot NLI scorer for detecting decision and conclusion steps."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from ..context import TraceContext
from ..models import resolve_model_source
from .base import BaseScorer, register_scorer

DEFAULT_NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
DEFAULT_HYPOTHESIS = (
    "This statement makes a decision, draws a conclusion, or changes direction."
)

_NLI_MODEL_CACHE: dict[tuple[str, str | None, str | None, bool], tuple[Any, Any, int, int | None]] = {}


@runtime_checkable
class NLIPredictorProtocol(Protocol):
    """Protocol for zero-shot NLI entailment predictors (real or mocked)."""

    @property
    def cache_key(self) -> str:
        """Deterministic key identifying predictor configuration for caching."""
        ...

    def entailment_scores(
        self,
        premises: Sequence[str],
        hypotheses: Sequence[str],
    ) -> np.ndarray:
        """Return entailment probability in [0, 1] for each premise."""
        ...


def resolve_nli_label_indices(id2label: dict[Any, str] | None) -> tuple[int, int | None]:
    """Find entailment and contradiction class indices case-insensitively."""
    if not id2label:
        return 0, 2

    entailment_idx: int | None = None
    contradiction_idx: int | None = None
    for raw_idx, raw_name in id2label.items():
        idx = int(raw_idx)
        label = str(raw_name).strip().lower()
        if "entail" in label:
            entailment_idx = idx
        elif "contradict" in label:
            contradiction_idx = idx

    if entailment_idx is None:
        raise ValueError(
            f"Could not find 'entailment' label in model id2label={id2label}"
        )
    return entailment_idx, contradiction_idx


class HuggingFaceNLIPredictor:
    """Lazy-loading HuggingFace cross-encoder NLI scorer."""

    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        batch_size: int = 16,
        max_length: int = 256,
        device: str | None = None,
        score_mode: Literal["entailment", "entailment_vs_contradiction"] = "entailment",
        local_files_only: bool | None = None,
        models_dir: str | Path | None = None,
        cache_dir: str | None = None,
    ) -> None:
        if score_mode not in ("entailment", "entailment_vs_contradiction"):
            raise ValueError(
                "score_mode must be 'entailment' or 'entailment_vs_contradiction', "
                f"got {score_mode!r}"
            )
        self.model_name = model_name
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.device = device
        self.score_mode = score_mode
        self.local_files_only = local_files_only
        self.models_dir = str(models_dir) if models_dir is not None else None
        self.cache_dir = str(cache_dir) if cache_dir is not None else None

    @property
    def cache_key(self) -> str:
        """Deterministic key identifying this NLI predictor setup."""
        return f"nli::{self.model_name}::mode={self.score_mode}::maxlen={self.max_length}"

    def _load(self) -> tuple[Any, Any, int, int | None, Any]:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "NLIDecisionScorer requires optional NLI dependencies. "
                "Install them with: pip install 'trace-compressor[nli]'"
            ) from exc

        resolved_source, offline = resolve_model_source(
            self.model_name,
            models_dir=self.models_dir,
            local_files_only=self.local_files_only,
        )
        resolved_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        key = (resolved_source, resolved_device, self.cache_dir, offline)
        if key not in _NLI_MODEL_CACHE:
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    resolved_source,
                    local_files_only=offline,
                    cache_dir=self.cache_dir,
                )
                model = AutoModelForSequenceClassification.from_pretrained(
                    resolved_source,
                    local_files_only=offline,
                    cache_dir=self.cache_dir,
                )
            except OSError as exc:
                if offline:
                    raise FileNotFoundError(
                        f"Offline mode is active and NLI model {self.model_name!r} "
                        f"(resolved: {resolved_source!r}) was not found locally. "
                        "Download weights via 'trace-compressor-models download' and set "
                        "models_dir / TRACE_COMPRESSOR_MODELS_DIR."
                    ) from exc
                raise
            model.to(resolved_device)
            model.eval()
            entail_idx, contra_idx = resolve_nli_label_indices(
                getattr(model.config, "id2label", None)
            )
            _NLI_MODEL_CACHE[key] = (tokenizer, model, entail_idx, contra_idx)

        tokenizer, model, entail_idx, contra_idx = _NLI_MODEL_CACHE[key]
        return tokenizer, model, entail_idx, contra_idx, torch

    def entailment_scores(
        self,
        premises: Sequence[str],
        hypotheses: Sequence[str],
    ) -> np.ndarray:
        """Compute max entailment probability per premise across hypotheses."""
        premise_list = list(premises)
        hypothesis_list = list(hypotheses)
        if not premise_list:
            return np.empty(0, dtype=np.float64)
        if not hypothesis_list:
            raise ValueError("hypotheses must be non-empty")

        tokenizer, model, entail_idx, contra_idx, torch = self._load()
        target_device = next(model.parameters()).device

        best_scores = np.zeros(len(premise_list), dtype=np.float64)
        with torch.no_grad():
            for hypothesis in hypothesis_list:
                hyp_scores: list[float] = []
                for start in range(0, len(premise_list), self.batch_size):
                    batch_premises = premise_list[start : start + self.batch_size]
                    encoded = tokenizer(
                        batch_premises,
                        [hypothesis] * len(batch_premises),
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    )
                    encoded = {k: v.to(target_device) for k, v in encoded.items()}
                    logits = model(**encoded).logits

                    if self.score_mode == "entailment_vs_contradiction" and contra_idx is not None:
                        pair_logits = logits[:, [entail_idx, contra_idx]]
                        probs = torch.softmax(pair_logits, dim=-1)[:, 0]
                    else:
                        probs = torch.softmax(logits, dim=-1)[:, entail_idx]

                    hyp_scores.extend(probs.detach().cpu().numpy().tolist())
                best_scores = np.maximum(best_scores, np.asarray(hyp_scores, dtype=np.float64))

        return np.clip(best_scores, 0.0, 1.0)


@register_scorer
class NLIDecisionScorer(BaseScorer):
    """Zero-shot NLI scorer estimating whether each step commits to a decision or conclusion."""

    name = "nli_decision"
    supported_kinds = frozenset({"thought"})

    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        hypothesis: str | None = None,
        hypotheses: Sequence[str] | None = None,
        batch_size: int = 16,
        max_length: int = 256,
        device: str | None = None,
        score_mode: Literal["entailment", "entailment_vs_contradiction"] = "entailment",
        predictor: NLIPredictorProtocol | None = None,
        local_files_only: bool | None = None,
        models_dir: str | Path | None = None,
        cache_dir: str | None = None,
    ) -> None:
        if hypotheses is not None and hypothesis is not None:
            raise ValueError("Pass either 'hypothesis' or 'hypotheses', not both")
        if hypotheses is not None:
            resolved_hypotheses = tuple(h.strip() for h in hypotheses if h and h.strip())
        elif hypothesis is not None:
            resolved_hypotheses = (hypothesis.strip(),) if hypothesis.strip() else ()
        else:
            resolved_hypotheses = (DEFAULT_HYPOTHESIS,)

        if not resolved_hypotheses:
            raise ValueError("At least one non-empty NLI hypothesis is required")

        self.model_name = model_name
        self.hypotheses = resolved_hypotheses
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.device = device
        self.score_mode = score_mode
        self.local_files_only = local_files_only
        self.models_dir = str(models_dir) if models_dir is not None else None
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self.predictor: NLIPredictorProtocol = predictor or HuggingFaceNLIPredictor(
            model_name=model_name,
            batch_size=batch_size,
            max_length=max_length,
            device=device,
            score_mode=score_mode,
            local_files_only=local_files_only,
            models_dir=models_dir,
            cache_dir=cache_dir,
        )

    def _cache_key(self) -> str:
        hyp_sig = " || ".join(self.hypotheses)
        return f"{self.predictor.cache_key}::hyps={hyp_sig}"

    def score(self, ctx: TraceContext) -> np.ndarray:
        """Compute zero-shot entailment scores in [0, 1] for ``thought`` steps."""
        n = ctx.num_steps
        if n == 0:
            return np.empty(0, dtype=np.float64)

        thought_indices = [
            i
            for i, step in enumerate(ctx.steps)
            if step.kind == "thought" and step.text.strip()
        ]
        if not thought_indices:
            return np.zeros(n, dtype=np.float64)

        thought_texts = [ctx.steps[i].text for i in thought_indices]
        scores = ctx.get_or_compute(
            self._cache_key(),
            lambda: self.predictor.entailment_scores(thought_texts, self.hypotheses),
        )
        arr = np.asarray(scores, dtype=np.float64)
        if arr.shape != (len(thought_indices),):
            raise ValueError(
                f"NLI predictor returned shape {arr.shape}, expected ({len(thought_indices)},)"
            )

        out = np.zeros(n, dtype=np.float64)
        out[thought_indices] = np.clip(arr, 0.0, 1.0)
        return out

    @classmethod
    def from_config(cls, params: dict[str, Any] | None = None) -> NLIDecisionScorer:
        return cls(**(params or {}))
