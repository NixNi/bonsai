"""Abstract scorer interface and plugin registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from ..context import TraceContext

SCORER_REGISTRY: dict[str, type[BaseScorer]] = {}


class BaseScorer(ABC):
    """Abstract base class for all step-level decision-point scorers."""

    name: str = "base"
    supported_kinds: frozenset[str] | None = None

    @abstractmethod
    def score(self, ctx: TraceContext) -> np.ndarray:
        """Compute raw 1D float scores of length ``ctx.num_steps``."""

    @classmethod
    def from_config(cls, params: dict[str, Any] | None = None) -> BaseScorer:
        """Instantiate this scorer from a YAML/dict configuration block."""
        return cls(**(params or {}))


def register_scorer(cls: type[BaseScorer]) -> type[BaseScorer]:
    """Class decorator registering a ``BaseScorer`` subclass by its ``name``."""
    if not issubclass(cls, BaseScorer):
        raise TypeError(f"{cls.__name__} must inherit from BaseScorer")
    scorer_name = getattr(cls, "name", "").strip()
    if not scorer_name:
        raise ValueError(f"{cls.__name__} must define a non-empty 'name' attribute")
    SCORER_REGISTRY[scorer_name] = cls
    return cls


def create_scorer(name: str, params: dict[str, Any] | None = None) -> BaseScorer:
    """Instantiate a registered scorer by name."""
    if name not in SCORER_REGISTRY:
        available = ", ".join(sorted(SCORER_REGISTRY)) or "<none>"
        raise KeyError(
            f"Unknown scorer '{name}'. Available scorers: {available}"
        )
    return SCORER_REGISTRY[name].from_config(params or {})
