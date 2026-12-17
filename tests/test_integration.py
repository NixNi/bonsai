"""Integration tests running real local encoder (multilingual-e5-small) on RU, EN & ZH traces."""

from __future__ import annotations

import json
from pathlib import Path

from trace_compressor import TraceCompressor, TraceDocument, TraceStep

REPO_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"

RU_DEBUG_TRACE = "\n".join(
    [
        "Пользователь жалуется на рост задержек API в сервисе заказов после утреннего релиза.",
        (
            "Сначала кажется, что проблема связана с нехваткой памяти в контейнерах "
            "Kubernetes, но метрики RSS выглядят стабильно?"
        ),
        (
            "Может быть, деградировал внешний шлюз оплаты или увеличился размер "
            "JSON-ответов?"
        ),
        (
            "Давайте посмотрим на профилирование базы данных и пул соединений "
            "PostgreSQL: там видны долгие ожидания блокировок на таблице orders."
        ),
        (
            "Оказывается, новая миграция добавила синхронный триггер аудита, который "
            "блокирует каждую транзакцию оформления заказа!"
        ),
        (
            "Ясно: синхронный триггер аудита в PostgreSQL является главной причиной "
            "деградации."
        ),
        "Как можно быстро устранить проблему без потери аудита и без длительного простоя?",
        (
            "Можно перенести запись событий аудита в асинхронную очередь RabbitMQ "
            "после коммита, либо переписать триггер на партиционированную таблицу."
        ),
        (
            "Но партиционирование потребует новой миграции и блокировки таблицы на "
            "проде, что сейчас слишком рискованно."
        ),
        (
            "Принимаем решение: отключаем синхронный триггер и переносим запись "
            "событий аудита в асинхронный воркер через RabbitMQ."
        ),
        (
            "После внедрения этого изменения нужно сразу проверить p99 задержку "
            "эндпоинта POST /orders и убедиться в отсутствии потерянных событий."
        ),
    ]
)

EN_ALGO_TRACE = "\n".join(
    [
        (
            "We need to find the longest subarray whose sum equals a target k in "
            "an array that may contain negative integers."
        ),
        (
            "A sliding window approach usually works for positive numbers, wait — can "
            "we shrink the left pointer reliably if negative numbers are present?"
        ),
        (
            "No, because adding or removing a negative element breaks monotonicity, "
            "so two pointers will miss valid subarrays!"
        ),
        "Let us reconsider using prefix sums instead of a sliding window.",
        (
            "If prefix[j] - prefix[i] == k, then the subarray from i + 1 to j has "
            "sum k, which means we only need to count how many times "
            "(current_prefix - k) appeared earlier."
        ),
        (
            "Storing prefix sum frequencies in a hash map reduces the time complexity "
            "from O(N^2) brute force down to O(N) time and O(N) space."
        ),
        (
            "Remember to initialize the hash map with {0: 1} so subarrays starting "
            "at index 0 are counted properly."
        ),
        (
            "Final decision: implement the single-pass prefix-sum hash map algorithm "
            "in O(N) time and validate with edge cases containing zeros and "
            "negative values."
        ),
    ]
)

RU_CACHE_TRACE_STEPS = [
    TraceStep(
        text=(
            "Нужно снизить нагрузку на каталог товаров при пиковых распродажах, "
            "сейчас база выдерживает около 800 RPS."
        ),
        id="t1",
        metadata={"stage": "problem"},
    ),
    TraceStep(
        text="Может быть достаточно просто поднять TTL кэша в Redis с 60 секунд до 15 минут?",
        id="t2",
        metadata={"stage": "hypothesis_1"},
    ),
    TraceStep(
        text=(
            "Если просто увеличить TTL, пользователи будут видеть устаревшие цены "
            "и остатки после обновления склада..."
        ),
        id="t3",
        metadata={"stage": "critique"},
    ),
    TraceStep(
        text=(
            "А что если инвалидировать ключи по событиям обновления товара из "
            "Kafka через write-through кэш?"
        ),
        id="t4",
        metadata={"stage": "hypothesis_2"},
    ),
    TraceStep(
        text=(
            "При таком подходе кэш всегда актуален, а чтение остается быстрым "
            "даже под нагрузкой 5000 RPS."
        ),
        id="t5",
        metadata={"stage": "analysis"},
    ),
    TraceStep(
        text=(
            "Фиксируем архитектуру: оставляем короткий страховочный TTL 5 минут и "
            "включаем точечную инвалидацию кэша по событиям Kafka."
        ),
        id="t6",
        metadata={"stage": "decision"},
    ),
    TraceStep(
        text="Дополнительно добавим метрику cache hit ratio и алерт при росте промахов выше 15%.",
        id="t7",
        metadata={"stage": "followup"},
    ),
]

ZH_DEBUG_TRACE = "\n".join(
    [
        "线上秒杀活动开始后，商品详情接口出现大面积超时。",
        "让我想想。",
        "是不是Redis带宽打满了，还是发生了缓存雪崩？",
        "监控显示同一秒有大量热点Key同时过期，穿透请求直接打垮了MySQL连接池！",
        "如果只是单纯把过期时间统一调长，热点数据更新后会长期出现脏读。",
        "我需要把答案写清楚。",
        "更稳妥的方案是：为TTL增加随机抖动，并使用互斥锁或逻辑过期在后台异步重建缓存。",
        "结论：采用随机TTL抖动加逻辑过期方案，保护MySQL并避免脏数据长期存在。",
    ]
)


def test_integration_ru_and_en_traces_with_fast_preset() -> None:
    compressor = TraceCompressor.from_config(REPO_CONFIG, preset="fast")

    # 1. Russian debugging & architecture trace (raw string)
    res_ru = compressor.compress(RU_DEBUG_TRACE)
    assert res_ru.total_steps >= 8
    assert 0 < len(res_ru.decision_points) < res_ru.total_steps
    assert 0.0 < res_ru.compression_ratio < 0.7
    assert set(res_ru.breakdown.keys()) == {
        "semantic_boundary",
        "graph_centrality",
        "structural_shift",
    }
    selected_ru_text = " ".join(dp.text for dp in res_ru.decision_points)
    assert any(
        marker in selected_ru_text
        for marker in ("триггер", "Принимаем решение", "RabbitMQ")
    )

    # 2. English algorithmic trace (raw string)
    res_en = compressor.compress(EN_ALGO_TRACE)
    assert res_en.total_steps >= 6
    assert 0 < len(res_en.decision_points) < res_en.total_steps
    assert 0.0 < res_en.compression_ratio < 0.7
    selected_en_text = " ".join(dp.text for dp in res_en.decision_points)
    assert any(
        marker in selected_en_text
        for marker in ("prefix", "hash map", "Final decision")
    )

    # 3. Russian caching trace (TraceDocument with IDs & metadata)
    res_doc = compressor.compress(TraceDocument(steps=RU_CACHE_TRACE_STEPS))
    assert res_doc.total_steps == 7
    assert len(res_doc.decision_points) >= 1
    assert 0.0 < res_doc.compression_ratio < 0.7
    for dp in res_doc.decision_points:
        assert dp.id is not None and dp.id.startswith("t")
        assert dp.metadata is not None and "stage" in dp.metadata

    # Verify serialization formats work end-to-end
    md = res_doc.to_markdown(include_breakdown=True)
    assert "## Score Breakdown" in md
    payload = json.loads(res_doc.to_json())
    assert payload["total_steps"] == 7
    assert len(payload["combined_scores"]) == 7

    # 4. Chinese reasoning trace (raw string)
    res_zh = compressor.compress(ZH_DEBUG_TRACE)
    assert res_zh.total_steps >= 6
    assert 0 < len(res_zh.decision_points) < res_zh.total_steps
    assert 0.0 < res_zh.compression_ratio < 0.7
    selected_zh_text = " ".join(dp.text for dp in res_zh.decision_points)
    assert any(
        marker in selected_zh_text
        for marker in ("MySQL", "脏读", "逻辑过期", "结论")
    )
