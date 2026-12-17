"""Unit tests for public data contracts and trace text splitter."""

from __future__ import annotations

import json

import numpy as np
import pytest

from trace_compressor import (
    CompressionResult,
    DecisionPoint,
    TraceDocument,
    TraceStep,
    split_trace_text,
)


def test_split_trace_text_multilingual_and_edge_cases() -> None:
    raw = (
        "Сначала проверим конфигурацию БД (напр. Postgres 15.2 и т.д. в кластере). "
        "Может быть проблема в пуле соединений?\n\n"
        "1. Проверить таймаут 3.14 сек. для e.g. фоновых задач.\n"
        "2. Переключиться на пул pgbouncer!\n"
        "- Зафиксировать лимит в 50 коннектов."
    )
    steps = split_trace_text(raw)
    assert len(steps) == 5
    assert "15.2" in steps[0]
    assert "т.д." in steps[0]
    assert steps[1] == "Может быть проблема в пуле соединений?"
    assert "3.14" in steps[2]
    assert "e.g." in steps[2]
    assert steps[3] == "Переключиться на пул pgbouncer!"
    assert steps[4] == "Зафиксировать лимит в 50 коннектов."


def test_split_trace_text_empty() -> None:
    assert split_trace_text("") == []
    assert split_trace_text("   \n\n  ") == []


def test_split_trace_text_chinese_cjk() -> None:
    raw = (
        "数据库查询延迟突然升高。是不是触发了锁等待？我们需要立刻排查！\n\n"
        "1、检查PostgreSQL活动连接与锁等待。\n"
        "2、关闭同步审计触发器。"
    )
    steps = split_trace_text(raw)
    assert steps == [
        "数据库查询延迟突然升高。",
        "是不是触发了锁等待？",
        "我们需要立刻排查！",
        "检查PostgreSQL活动连接与锁等待。",
        "关闭同步审计触发器。",
    ]


def test_trace_step_and_document_constructors() -> None:
    step = TraceStep(text="Step one.", id="s-1", metadata={"turn": 1, "lang": "en"})
    doc_from_steps = TraceDocument.from_steps([step, "Step two.", "   "])
    assert len(doc_from_steps) == 2
    assert doc_from_steps.texts == ["Step one.", "Step two."]
    assert doc_from_steps.steps[0].id == "s-1"
    assert doc_from_steps.steps[0].metadata == {"turn": 1, "lang": "en"}

    doc_from_text = TraceDocument.from_text("First step. Second step.")
    assert doc_from_text.texts == ["First step.", "Second step."]


def test_trace_step_validation() -> None:
    with pytest.raises(TypeError):
        TraceStep(text=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TraceStep(text="ok", metadata="bad")  # type: ignore[arg-type]


def test_compression_result_exports() -> None:
    dp = DecisionPoint(
        step_index=1,
        text="Переходим на асинхронную очередь.",
        score=0.875,
        module_scores={"semantic_boundary": 0.9, "graph_centrality": 0.8},
        id="step-1",
        metadata={"author": "planner", "confidence": 0.95},
    )
    result = CompressionResult(
        decision_points=[dp],
        compression_ratio=0.5,
        breakdown={
            "semantic_boundary": np.array([0.2, 0.9]),
            "graph_centrality": np.array([0.4, 0.8]),
        },
        combined_scores=np.array([0.28, 0.875]),
        total_steps=2,
        total_chars=60,
        compressed_chars=33,
    )

    assert result.char_compression_ratio == pytest.approx(33 / 60)

    md = result.to_markdown(include_scores=True, include_breakdown=True)
    assert "# Decision Points Summary" in md
    assert "[Step 1]" in md
    assert "`step-1`" in md
    assert "Переходим на асинхронную очередь." in md
    assert "## Score Breakdown" in md
    assert "| 1 | ★ | 0.875 |" in md

    as_dict = result.to_dict()
    assert as_dict["decision_points"][0]["id"] == "step-1"
    assert as_dict["decision_points"][0]["metadata"] == {
        "author": "planner",
        "confidence": 0.95,
    }
    assert isinstance(as_dict["breakdown"]["semantic_boundary"], list)

    json_str = result.to_json()
    parsed = json.loads(json_str)
    assert parsed["total_steps"] == 2
    assert parsed["decision_points"][0]["text"] == "Переходим на асинхронную очередь."
