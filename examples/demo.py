"""Demonstration of trace_compressor Public API, config presets, and breakdown output."""

from __future__ import annotations

from pathlib import Path

from trace_compressor import (
    GraphCentralityScorer,
    SemanticBoundaryScorer,
    StructuralShiftScorer,
    TraceCompressor,
    TraceDocument,
    TraceStep,
)

RU_TRACE = "\n".join(
    [
        (
            "Нам нужно ускорить индексацию документов в поисковом движке, "
            "сейчас пересчет занимает 4 ч."
        ),
        (
            "Сначала кажется, что узким местом является чтение файлов с диска, "
            "но iostat показывает загрузку всего 12%?"
        ),
        (
            "Может быть, проблема в сериализации JSON между воркерами или в "
            "однопоточной токенизации текста?"
        ),
        "Профилирование показало, что 75% CPU уходит на повторный разбор неизмененных абзацев.",
        (
            "Если добавить кэширование токенизированных чанков по SHA-256 хэшу "
            "текста, повторная индексация пропустит неизмененные блоки!"
        ),
        (
            "Но кэш в локальной памяти процесса не переживет перезапуск воркера, "
            "а Redis может стать узким горлышком по сети."
        ),
        (
            "Решено: храним хэш-кэш токенов в локальном RocksDB на каждом шарде и "
            "добавляем инкрементальное обновление по diff."
        ),
        "После выката нужно замерить время инкрементального прогона и размер диска под RocksDB.",
    ]
)

EN_STEPS = [
    TraceStep(
        text="Should we migrate our microservice REST endpoints to gRPC right now?",
        id="step-0",
        metadata={"phase": "question"},
    ),
    TraceStep(
        text="Most latency comes from database joins rather than HTTP/JSON serialization...",
        id="step-1",
        metadata={"phase": "evidence"},
    ),
    TraceStep(
        text=(
            "Migrating external clients to protobuf would require breaking API "
            "changes across three teams."
        ),
        id="step-2",
        metadata={"phase": "risk"},
    ),
    TraceStep(
        text="Keep public REST JSON API and optimize SQL queries with read replicas.",
        id="step-3",
        metadata={"phase": "decision"},
    ),
    TraceStep(
        text=(
            "Track p95 latency for two weeks before revisiting internal gRPC "
            "between worker services."
        ),
        id="step-4",
        metadata={"phase": "verification"},
    ),
]


def main() -> None:
    config_path = Path(__file__).resolve().parent.parent / "config.yaml"

    print("=== 1. Declarative YAML preset ('fast') on raw RU trace ===")
    fast_compressor = TraceCompressor.from_config(config_path, preset="fast")
    ru_result = fast_compressor.compress(RU_TRACE)
    print(ru_result.to_markdown(include_scores=True, include_breakdown=True))

    print("=== 2. Explicit TraceCompressor on TraceDocument (with metadata) ===")
    explicit_compressor = TraceCompressor(
        scorers=[
            (SemanticBoundaryScorer(), 0.5),
            (GraphCentralityScorer(), 0.3),
            (StructuralShiftScorer(), 0.2),
        ],
        peak_distance=2,
        min_score=0.50,
    )
    en_result = explicit_compressor.compress(TraceDocument(steps=EN_STEPS))
    print(en_result.to_markdown(include_scores=True, include_breakdown=True))

    print("=== 3. Dynamic module removal + JSON export ===")
    explicit_compressor.remove_scorer("graph_centrality")
    print("Active scorers after removal:", explicit_compressor.scorer_names)
    re_compressed = explicit_compressor.compress(TraceDocument(steps=EN_STEPS))
    print(re_compressed.to_json())


if __name__ == "__main__":
    main()
