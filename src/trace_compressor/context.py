"""Lazy per-document memoization context shared across scorers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from .types import TraceDocument, TraceStep

T = TypeVar("T")


class TraceContext:
    """Wraps a TraceDocument and caches expensive intermediate artifacts per document."""

    def __init__(self, document: TraceDocument) -> None:
        self.document = document
        self._cache: dict[str, Any] = {}

    @property
    def steps(self) -> list[TraceStep]:
        """Return steps from the underlying TraceDocument."""
        return self.document.steps

    @property
    def texts(self) -> list[str]:
        """Return raw step texts from the underlying TraceDocument."""
        return self.document.texts

    @property
    def semantic_texts(self) -> list[str]:
        """Return semantic step texts (supporting tool-use steps)."""
        return self.document.semantic_texts

    @property
    def num_steps(self) -> int:
        """Return total number of steps in the document."""
        return len(self.document.steps)

    def get_or_compute(self, key: str, fn: Callable[[], T]) -> T:
        """Return cached value for ``key`` or compute, store, and return ``fn()``."""
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def has(self, key: str) -> bool:
        """Check whether ``key`` is present in the cache."""
        return key in self._cache

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve a cached value without computing it."""
        return self._cache.get(key, default)

    def invalidate(self, key: str | None = None) -> None:
        """Clear a single cache entry or the entire cache when ``key`` is None."""
        if key is None:
            self._cache.clear()
        else:
            self._cache.pop(key, None)

    def cached_keys(self) -> list[str]:
        """Return list of currently cached artifact keys."""
        return list(self._cache.keys())
