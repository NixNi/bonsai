"""Generate a self-contained interactive HTML report demonstrating trace_compressor."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from trace_compressor import CompressionResult, TraceCompressor, TraceDocument, TraceStep

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"
OUTPUT_HTML = Path(__file__).resolve().parent / "report.html"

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

RU_CACHE_STEPS = [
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

RU_INDEX_TRACE = "\n".join(
    [
        (
            "Нам нужно ускорить индексацию документов в поисковом движке, "
            "сейчас полный пересчет занимает 4 часа."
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


def _serialize_trace_case(
    *,
    key: str,
    title: str,
    subtitle: str,
    input_mode: str,
    source: str | TraceDocument,
    compressor: TraceCompressor,
    result: CompressionResult,
    latency_ms: float,
    ablation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    doc = (
        source
        if isinstance(source, TraceDocument)
        else TraceDocument.from_text(source, splitter=compressor.splitter)
    )
    steps_payload = [
        {
            "index": idx,
            "text": step.text,
            "id": step.id,
            "metadata": step.metadata,
        }
        for idx, step in enumerate(doc.steps)
    ]
    return {
        "key": key,
        "title": title,
        "subtitle": subtitle,
        "input_mode": input_mode,
        "latency_ms": round(latency_ms, 2),
        "steps": steps_payload,
        "result": result.to_dict(),
        "markdown": result.to_markdown(include_scores=True, include_breakdown=True),
        "json": result.to_json(indent=2),
        "ablation": ablation,
    }


def _build_report_data() -> dict[str, Any]:
    compressor = TraceCompressor.from_config(CONFIG_PATH, preset="fast")
    # Warm up encoder once so per-trace latency reflects real CPU inference speed
    warm_t0 = time.perf_counter()
    _ = compressor.compress("Прогрев энкодера. Фиксируем готовность.")
    warmup_ms = round((time.perf_counter() - warm_t0) * 1000.0, 1)

    cases: list[dict[str, Any]] = []
    raw_specs: list[tuple[str, str, str, str, str | TraceDocument]] = [
        (
            "ru_debug",
            "1. RU — Отладка API (PostgreSQL / RabbitMQ)",
            "Сырой текст (str) • Поиск причины деградации и выбор асинхронного решения",
            "str",
            RU_DEBUG_TRACE,
        ),
        (
            "en_algo",
            "2. EN — Algorithmic Design (Subarray Sum = K)",
            "Сырой текст (str) • Отказ от Sliding Window в пользу Prefix Sum + Hash Map",
            "str",
            EN_ALGO_TRACE,
        ),
        (
            "ru_cache",
            "3. RU — Кэширование каталога (TraceDocument)",
            "Типизированный TraceDocument • Проброс id и metadata (stage) в DecisionPoint",
            "TraceDocument",
            TraceDocument(steps=RU_CACHE_STEPS),
        ),
        (
            "ru_index",
            "4. RU — Индексация и абляция модулей",
            "Сырой текст (str) • Сравнение полного ансамбля и удаления graph_centrality",
            "str + ablation",
            RU_INDEX_TRACE,
        ),
    ]

    for key, title, subtitle, input_mode, source in raw_specs:
        t0 = time.perf_counter()
        res = compressor.compress(source)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not res.decision_points:
            raise RuntimeError(f"Expected non-empty decision_points for case '{key}'")

        ablation_payload: dict[str, Any] | None = None
        if key == "ru_index":
            ablated = TraceCompressor.from_config(CONFIG_PATH, preset="fast")
            ablated.remove_scorer("graph_centrality")
            t_ab0 = time.perf_counter()
            ab_res = ablated.compress(source)
            ab_ms = (time.perf_counter() - t_ab0) * 1000.0
            ablation_payload = {
                "removed_scorer": "graph_centrality",
                "remaining_scorers": ablated.scorer_names,
                "latency_ms": round(ab_ms, 2),
                "result": ab_res.to_dict(),
            }

        cases.append(
            _serialize_trace_case(
                key=key,
                title=title,
                subtitle=subtitle,
                input_mode=input_mode,
                source=source,
                compressor=compressor,
                result=res,
                latency_ms=elapsed_ms,
                ablation=ablation_payload,
            )
        )

    weights = {name: weight for name, (_, weight) in compressor._scorers.items()}
    return {
        "meta": {
            "preset": "fast",
            "model": "cointegrated/rubert-tiny2",
            "warmup_ms": warmup_ms,
            "pipeline": {
                "peak_distance": compressor.pipeline.peak_distance,
                "min_score": compressor.pipeline.min_score,
                "prominence": compressor.pipeline.prominence or 0.0,
                "normalization": compressor.pipeline.normalization,
                "include_edges": compressor.pipeline.include_edges,
            },
            "weights": weights,
        },
        "cases": cases,
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>TraceCompressor — Демонстрация сжатия трейсов рассуждений</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --panel-alt: #162033;
      --border: #334155;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-soft: rgba(56, 189, 248, 0.14);
      --gold: #f59e0b;
      --gold-soft: rgba(245, 158, 11, 0.16);
      --green: #34d399;
      --purple: #a78bfa;
      --pink: #f472b6;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      line-height: 1.5;
    }
    .container {
      max-width: 1380px;
      margin: 0 auto;
      padding: 24px 20px 48px;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      margin-bottom: 20px;
      padding-bottom: 18px;
      border-bottom: 1px solid var(--border);
    }
    h1 {
      margin: 0 0 6px;
      font-size: 24px;
      font-weight: 700;
      letter-spacing: -0.02em;
    }
    .subtitle {
      margin: 0;
      color: var(--muted);
      font-size: 14px;
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px;
      margin-bottom: 20px;
    }
    .kpi {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
    }
    .kpi-label {
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
    }
    .kpi-value {
      font-size: 20px;
      font-weight: 700;
      margin-top: 2px;
      color: #f8fafc;
    }
    .kpi-sub {
      font-size: 12px;
      color: var(--muted);
      margin-top: 2px;
    }
    .tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 18px;
    }
    .tab-btn {
      background: var(--panel);
      color: var(--muted);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 9px 14px;
      cursor: pointer;
      font-size: 13px;
      font-weight: 600;
      transition: all 0.15s ease;
    }
    .tab-btn:hover { color: var(--text); border-color: var(--accent); }
    .tab-btn.active {
      background: var(--accent-soft);
      color: var(--accent);
      border-color: var(--accent);
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
      margin-bottom: 18px;
    }
    .card-header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 12px;
    }
    .card-title {
      font-size: 16px;
      font-weight: 700;
      margin: 0;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-size: 11px;
      font-weight: 600;
      padding: 3px 8px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--panel-alt);
      color: var(--text);
      font-family: var(--mono);
    }
    .badge.gold {
      background: var(--gold-soft);
      border-color: rgba(245, 158, 11, 0.5);
      color: #fcd34d;
    }
    .badge.accent {
      background: var(--accent-soft);
      border-color: rgba(56, 189, 248, 0.45);
      color: var(--accent);
    }
    .controls-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
      margin-top: 8px;
    }
    .control-item label {
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 4px;
    }
    .control-item label span.val {
      color: var(--text);
      font-family: var(--mono);
      font-weight: 600;
    }
    input[type="range"] {
      width: 100%;
      accent-color: var(--accent);
      cursor: pointer;
    }
    .btn {
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 6px 11px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
    }
    .btn:hover { border-color: var(--accent); color: var(--accent); }
    .two-col {
      display: grid;
      grid-template-columns: 1.15fr 0.95fr;
      gap: 18px;
      align-items: start;
    }
    @media (max-width: 980px) {
      .two-col { grid-template-columns: 1fr; }
    }
    .step-list {
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .step-item {
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-left: 3px solid var(--border);
      border-radius: 9px;
      padding: 11px 13px;
      transition: border-color 0.15s ease, background 0.15s ease;
    }
    .step-item.is-peak {
      background: rgba(245, 158, 11, 0.08);
      border-color: rgba(245, 158, 11, 0.45);
      border-left: 4px solid var(--gold);
    }
    .step-top {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 6px;
    }
    .step-meta {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      align-items: center;
    }
    .step-text {
      font-size: 14px;
      color: #f1f5f9;
      margin-bottom: 8px;
    }
    .mini-bars {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 8px;
    }
    .mini-bar-wrap { font-size: 11px; color: var(--muted); }
    .mini-bar-row {
      display: flex;
      justify-content: space-between;
      margin-bottom: 2px;
      font-family: var(--mono);
    }
    .bar-track {
      height: 5px;
      border-radius: 99px;
      background: #0f172a;
      overflow: hidden;
    }
    .bar-fill { height: 100%; border-radius: 99px; }
    .dp-card {
      background: rgba(56, 189, 248, 0.07);
      border: 1px solid rgba(56, 189, 248, 0.32);
      border-radius: 9px;
      padding: 12px 14px;
      margin-bottom: 10px;
    }
    .subtabs {
      display: flex;
      gap: 6px;
      margin-bottom: 10px;
    }
    .subtab-btn {
      background: var(--panel-alt);
      color: var(--muted);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 5px 10px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
    }
    .subtab-btn.active {
      color: var(--accent);
      border-color: var(--accent);
      background: var(--accent-soft);
    }
    pre.code-box {
      background: #0b1120;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      font-family: var(--mono);
      font-size: 12px;
      color: #cbd5e1;
      overflow-x: auto;
      max-height: 440px;
      margin: 0;
      white-space: pre-wrap;
    }
    .legend {
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 12px;
      color: var(--muted);
      margin-top: 8px;
    }
    .legend-item { display: inline-flex; align-items: center; gap: 6px; }
    .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
    .ablation-box {
      margin-top: 14px;
      padding: 12px 14px;
      border-radius: 9px;
      border: 1px dashed rgba(167, 139, 250, 0.5);
      background: rgba(167, 139, 250, 0.06);
    }
    svg.chart { width: 100%; height: 240px; display: block; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>TraceCompressor — Сжатие трейсов рассуждений в Decision Points</h1>
        <p class="subtitle">
          Локальный плагинный пайплайн без больших LLM:
          <code>SemanticBoundaryScorer</code> + <code>GraphCentralityScorer</code> +
          <code>StructuralShiftScorer</code>
        </p>
      </div>
      <div id="header-badges" class="step-meta"></div>
    </header>

    <section class="kpi-grid" id="kpi-grid"></section>
    <nav class="tabs" id="trace-tabs"></nav>

    <section class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title" id="case-title"></h2>
          <div class="subtitle" id="case-subtitle"></div>
        </div>
        <div class="step-meta" id="case-badges"></div>
      </div>
      <div id="chart-container"></div>
      <div class="legend">
        <span class="legend-item">
          <span class="dot" style="background:#f8fafc"></span> Combined Score
        </span>
        <span class="legend-item">
          <span class="dot" style="background:#38bdf8"></span> Semantic Boundary
        </span>
        <span class="legend-item">
          <span class="dot" style="background:#34d399"></span> Graph Centrality
        </span>
        <span class="legend-item">
          <span class="dot" style="background:#a78bfa"></span> Structural Shift
        </span>
        <span class="legend-item">
          <span class="dot" style="background:#f59e0b"></span> Выбранный Decision Point (★)
        </span>
      </div>
    </section>

    <section class="card">
      <div class="card-header">
        <div>
          <h3 class="card-title">
            Интерактивный тюнинг весов и порогов (live-пересчет на клиенте)
          </h3>
          <div class="subtitle" id="tuning-status"></div>
        </div>
        <button class="btn" id="reset-btn">Сбросить к preset «fast»</button>
      </div>
      <div class="controls-grid">
        <div class="control-item">
          <label>min_score <span class="val" id="val-min-score"></span></label>
          <input type="range" id="ctrl-min-score" min="0.20" max="0.90" step="0.01" />
        </div>
        <div class="control-item">
          <label>peak_distance <span class="val" id="val-peak-dist"></span></label>
          <input type="range" id="ctrl-peak-dist" min="1" max="5" step="1" />
        </div>
        <div class="control-item">
          <label>weight: semantic_boundary <span class="val" id="val-w-sem"></span></label>
          <input type="range" id="ctrl-w-sem" min="0" max="1" step="0.05" />
        </div>
        <div class="control-item">
          <label>weight: graph_centrality <span class="val" id="val-w-graph"></span></label>
          <input type="range" id="ctrl-w-graph" min="0" max="1" step="0.05" />
        </div>
        <div class="control-item">
          <label>weight: structural_shift <span class="val" id="val-w-struct"></span></label>
          <input type="range" id="ctrl-w-struct" min="0" max="1" step="0.05" />
        </div>
      </div>
    </section>

    <div class="two-col">
      <section class="card">
        <div class="card-header">
          <h3 class="card-title">Исходный трейс по шагам</h3>
          <span class="badge" id="steps-count-badge"></span>
        </div>
        <div class="step-list" id="steps-list"></div>
      </section>

      <section class="card">
        <div class="card-header">
          <h3 class="card-title">Результат сжатия и экспорт</h3>
          <button class="btn" id="copy-btn">Копировать вывод</button>
        </div>
        <div class="subtabs">
          <button class="subtab-btn active" data-view="cards">Decision Points</button>
          <button class="subtab-btn" data-view="markdown">.to_markdown()</button>
          <button class="subtab-btn" data-view="json">.to_json()</button>
        </div>
        <div id="output-panel"></div>
        <div id="ablation-panel"></div>
      </section>
    </div>
  </div>

  <script id="report-data" type="application/json">__REPORT_DATA_JSON__</script>
  <script>
    const DATA = JSON.parse(document.getElementById("report-data").textContent);
    const BASELINE = DATA.meta.pipeline;
    const BASE_W = DATA.meta.weights;

    let activeCaseIdx = 0;
    let activeView = "cards";
    let state = {
      minScore: BASELINE.min_score,
      peakDist: BASELINE.peak_distance,
      wSem: BASE_W.semantic_boundary ?? 0.5,
      wGraph: BASE_W.graph_centrality ?? 0.3,
      wStruct: BASE_W.structural_shift ?? 0.2,
    };

    function escapeHtml(str) {
      return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function isBaselineState() {
      return (
        Math.abs(state.minScore - BASELINE.min_score) < 1e-6 &&
        state.peakDist === BASELINE.peak_distance &&
        Math.abs(state.wSem - (BASE_W.semantic_boundary ?? 0.5)) < 1e-6 &&
        Math.abs(state.wGraph - (BASE_W.graph_centrality ?? 0.3)) < 1e-6 &&
        Math.abs(state.wStruct - (BASE_W.structural_shift ?? 0.2)) < 1e-6
      );
    }

    function computeLiveResult(c) {
      if (isBaselineState()) {
        return {
          combined: c.result.combined_scores,
          peaks: c.result.decision_points.map((d) => d.step_index),
          isExactPython: true,
        };
      }
      const bd = c.result.breakdown;
      const n = c.steps.length;
      const wTotal = Math.max(state.wSem + state.wGraph + state.wStruct, 1e-9);
      const combined = [];
      for (let i = 0; i < n; i++) {
        const s =
          (state.wSem * (bd.semantic_boundary?.[i] ?? 0) +
            state.wGraph * (bd.graph_centrality?.[i] ?? 0) +
            state.wStruct * (bd.structural_shift?.[i] ?? 0)) /
          wTotal;
        combined.push(Math.min(1, Math.max(0, s)));
      }

      // Mirror scipy.signal.find_peaks with edge padding + distance + height + prominence
      const minV = Math.min(...combined);
      const padded = [minV - 1e-9, ...combined, minV - 1e-9];
      const candidates = [];
      const promMin = BASELINE.prominence || 0;
      for (let i = 1; i < padded.length - 1; i++) {
        const isLocalMax = padded[i] > padded[i - 1] && padded[i] >= padded[i + 1];
        if (isLocalMax && padded[i] >= state.minScore) {
          let leftMin = padded[i];
          for (let l = i - 1; l >= 0; l--) {
            leftMin = Math.min(leftMin, padded[l]);
            if (padded[l] > padded[i]) break;
          }
          let rightMin = padded[i];
          for (let r = i + 1; r < padded.length; r++) {
            rightMin = Math.min(rightMin, padded[r]);
            if (padded[r] > padded[i]) break;
          }
          const prom = padded[i] - Math.max(leftMin, rightMin);
          if (prom >= promMin) {
            candidates.push({ idx: i - 1, val: padded[i] });
          }
        }
      }
      candidates.sort((a, b) => b.val - a.val);
      const kept = [];
      for (const cand of candidates) {
        if (kept.every((k) => Math.abs(k - cand.idx) >= state.peakDist)) {
          kept.push(cand.idx);
        }
      }
      kept.sort((a, b) => a - b);
      return { combined, peaks: kept, isExactPython: false };
    }

    function renderHeaderAndKpis() {
      document.getElementById("header-badges").innerHTML = `
        <span class="badge accent">preset: ${escapeHtml(DATA.meta.preset)}</span>
        <span class="badge">${escapeHtml(DATA.meta.model)}</span>
        <span class="badge">warmup: ${DATA.meta.warmup_ms} ms</span>
      `;
      const avgRatio =
        DATA.cases.reduce((acc, c) => acc + c.result.compression_ratio, 0) / DATA.cases.length;
      const avgLatency =
        DATA.cases.reduce((acc, c) => acc + c.latency_ms, 0) / DATA.cases.length;
      const totalSteps = DATA.cases.reduce((acc, c) => acc + c.result.total_steps, 0);
      const totalDps = DATA.cases.reduce((acc, c) => acc + c.result.decision_points.length, 0);

      document.getElementById("kpi-grid").innerHTML = `
        <div class="kpi">
          <div class="kpi-label">Проверено трейсов</div>
          <div class="kpi-value">${DATA.cases.length}</div>
          <div class="kpi-sub">RU и EN, str и TraceDocument</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Выделено Decision Points</div>
          <div class="kpi-value">${totalDps} / ${totalSteps}</div>
          <div class="kpi-sub">суммарно по всем примерам</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Среднее сжатие</div>
          <div class="kpi-value">${(avgRatio * 100).toFixed(0)}%</div>
          <div class="kpi-sub">доля оставленных шагов</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Скорость на CPU</div>
          <div class="kpi-value">${avgLatency.toFixed(1)} ms</div>
          <div class="kpi-sub">в среднем на 1 трейс</div>
        </div>
      `;
    }

    function renderTabs() {
      const nav = document.getElementById("trace-tabs");
      nav.innerHTML = DATA.cases
        .map(
          (c, i) =>
            `<button class="tab-btn ${i === activeCaseIdx ? "active" : ""}" data-idx="${i}">
              ${escapeHtml(c.title)}
            </button>`
        )
        .join("");
      nav.querySelectorAll(".tab-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          activeCaseIdx = Number(btn.dataset.idx);
          renderAll();
        });
      });
    }

    function renderChart(c, live) {
      const n = c.steps.length;
      const w = 900;
      const h = 230;
      const padL = 42;
      const padR = 20;
      const padT = 18;
      const padB = 30;
      const plotW = w - padL - padR;
      const plotH = h - padT - padB;
      const xOf = (i) => (n <= 1 ? padL + plotW / 2 : padL + (i / (n - 1)) * plotW);
      const yOf = (v) => padT + (1 - v) * plotH;

      const buildLine = (arr, color, width, dash = "") => {
        if (!arr || arr.length === 0) return "";
        const pts = arr.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
        return `<polyline fill="none" stroke="${color}" stroke-width="${width}" ${
          dash ? `stroke-dasharray="${dash}"` : ""
        } points="${pts}" />`;
      };

      const bd = c.result.breakdown;
      const peakSet = new Set(live.peaks);
      const gridLines = [0, 0.25, 0.5, 0.75, 1.0]
        .map((v) => {
          const y = yOf(v).toFixed(1);
          const lblY = (Number(y) + 4).toFixed(1);
          return `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}"
                    stroke="#334155" stroke-width="1" opacity="0.45" />
                  <text x="${padL - 8}" y="${lblY}" text-anchor="end"
                    fill="#94a3b8" font-size="10">${v.toFixed(2)}</text>`;
        })
        .join("");

      const thrY = yOf(state.minScore).toFixed(1);
      const thrLblY = (Number(thrY) - 5).toFixed(1);
      const thresholdLine = `<line x1="${padL}" y1="${thrY}" x2="${w - padR}" y2="${thrY}"
        stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="6 4" opacity="0.85" />
      <text x="${w - padR}" y="${thrLblY}" text-anchor="end"
        fill="#fcd34d" font-size="10">min_score=${state.minScore.toFixed(2)}</text>`;

      const xLabels = c.steps
        .map(
          (s, i) =>
            `<text x="${xOf(i).toFixed(1)}" y="${
              h - 8
            }" text-anchor="middle" fill="${
              peakSet.has(i) ? "#fcd34d" : "#94a3b8"
            }" font-size="11" font-weight="${peakSet.has(i) ? "700" : "400"}">S${i}</text>`
        )
        .join("");

      const markers = live.combined
        .map((v, i) => {
          const cx = xOf(i).toFixed(1);
          const cy = yOf(v).toFixed(1);
          if (peakSet.has(i)) {
            const lblY = (Number(cy) - 11).toFixed(1);
            return `<circle cx="${cx}" cy="${cy}" r="7"
                      fill="#f59e0b" stroke="#0f172a" stroke-width="2" />
                    <text x="${cx}" y="${lblY}" text-anchor="middle"
                      fill="#fcd34d" font-size="11" font-weight="700">★ ${v.toFixed(2)}</text>`;
          }
          return `<circle cx="${cx}" cy="${cy}" r="3.5" fill="#e2e8f0" opacity="0.7" />`;
        })
        .join("");

      document.getElementById("chart-container").innerHTML = `
        <svg class="chart" viewBox="0 0 ${w} ${h}" preserveAspectRatio="xMidYMid meet">
          ${gridLines}
          ${thresholdLine}
          ${buildLine(bd.semantic_boundary, "#38bdf8", 1.8, "4 3")}
          ${buildLine(bd.graph_centrality, "#34d399", 1.8, "2 3")}
          ${buildLine(bd.structural_shift, "#a78bfa", 1.8, "6 3")}
          ${buildLine(live.combined, "#f8fafc", 2.8)}
          ${markers}
          ${xLabels}
        </svg>
      `;
    }

    function renderSteps(c, live) {
      const peakSet = new Set(live.peaks);
      const bd = c.result.breakdown;
      document.getElementById("steps-count-badge").textContent = `${c.steps.length} шагов`;

      document.getElementById("steps-list").innerHTML = c.steps
        .map((step, i) => {
          const isPeak = peakSet.has(i);
          const sem = bd.semantic_boundary?.[i] ?? 0;
          const gr = bd.graph_centrality?.[i] ?? 0;
          const st = bd.structural_shift?.[i] ?? 0;
          const comb = live.combined[i] ?? 0;
          const idBadge = step.id ? `<span class="badge">${escapeHtml(step.id)}</span>` : "";
          const metaBadge = step.metadata
            ? `<span class="badge">${escapeHtml(JSON.stringify(step.metadata))}</span>`
            : "";

          return `
            <div class="step-item ${isPeak ? "is-peak" : ""}">
              <div class="step-top">
                <div class="step-meta">
                  <span class="badge ${isPeak ? "gold" : ""}">${
            isPeak ? "★ " : ""
          }Step ${i}</span>
                  ${idBadge}
                  ${metaBadge}
                </div>
                <span class="badge ${isPeak ? "gold" : ""}">score=${comb.toFixed(3)}</span>
              </div>
              <div class="step-text">${escapeHtml(step.text)}</div>
              <div class="mini-bars">
                <div class="mini-bar-wrap">
                  <div class="mini-bar-row">
                    <span>semantic</span><span>${sem.toFixed(2)}</span>
                  </div>
                  <div class="bar-track"><div class="bar-fill" style="width:${(
                    sem * 100
                  ).toFixed(0)}%;background:#38bdf8"></div></div>
                </div>
                <div class="mini-bar-wrap">
                  <div class="mini-bar-row"><span>graph</span><span>${gr.toFixed(2)}</span></div>
                  <div class="bar-track"><div class="bar-fill" style="width:${(
                    gr * 100
                  ).toFixed(0)}%;background:#34d399"></div></div>
                </div>
                <div class="mini-bar-wrap">
                  <div class="mini-bar-row"><span>structural</span><span>${st.toFixed(
                    2
                  )}</span></div>
                  <div class="bar-track"><div class="bar-fill" style="width:${(
                    st * 100
                  ).toFixed(0)}%;background:#a78bfa"></div></div>
                </div>
              </div>
            </div>
          `;
        })
        .join("");
    }

    function buildLiveMarkdown(c, live) {
      if (live.isExactPython) return c.markdown;
      const ratio = (live.peaks.length / c.steps.length).toFixed(2);
      const summaryLine =
        `- **Selected steps:** ${live.peaks.length} / ${c.steps.length}` +
        ` (\`compression_ratio=${ratio}\`)`;
      const lines = [
        "# Decision Points Summary (Live Preview)",
        "",
        summaryLine,
        "",
      ];
      if (live.peaks.length === 0) {
        lines.push("_No decision points exceeded the selection threshold._");
      } else {
        live.peaks.forEach((idx, pos) => {
          const step = c.steps[idx];
          const bd = c.result.breakdown;
          const idTag = step.id ? ` \`${step.id}\`` : "";
          lines.push(
            `${pos + 1}. **[Step ${idx}]${idTag}** (score=\`${live.combined[idx].toFixed(
              3
            )}\`; semantic_boundary=${(bd.semantic_boundary?.[idx] ?? 0).toFixed(
              2
            )}, graph_centrality=${(bd.graph_centrality?.[idx] ?? 0).toFixed(
              2
            )}, structural_shift=${(bd.structural_shift?.[idx] ?? 0).toFixed(2)})`
          );
          lines.push(`   ${step.text}`);
          lines.push("");
        });
      }
      return lines.join("\\n");
    }

    function buildLiveJson(c, live) {
      if (live.isExactPython) return c.json;
      return JSON.stringify(
        {
          decision_points: live.peaks.map((idx) => ({
            step_index: idx,
            text: c.steps[idx].text,
            score: Number(live.combined[idx].toFixed(4)),
            id: c.steps[idx].id,
            metadata: c.steps[idx].metadata,
          })),
          compression_ratio: Number((live.peaks.length / c.steps.length).toFixed(4)),
          combined_scores: live.combined.map((v) => Number(v.toFixed(4))),
        },
        null,
        2
      );
    }

    function renderOutputPanel(c, live) {
      const panel = document.getElementById("output-panel");
      if (activeView === "cards") {
        if (live.peaks.length === 0) {
          const thrStr = state.minScore.toFixed(2);
          panel.innerHTML =
            `<p class="subtitle">Ни один шаг не превысил порог ` +
            `<code>min_score=${thrStr}</code>.</p>`;
        } else {
          panel.innerHTML = live.peaks
            .map((idx, pos) => {
              const step = c.steps[idx];
              const bd = c.result.breakdown;
              const idBadge = step.id ? `<span class="badge">${escapeHtml(step.id)}</span>` : "";
              const metaBadge = step.metadata
                ? `<span class="badge">${escapeHtml(JSON.stringify(step.metadata))}</span>`
                : "";
              return `
                <div class="dp-card">
                  <div class="step-top">
                    <div class="step-meta">
                      <span class="badge accent">#${pos + 1} • Step ${idx}</span>
                      ${idBadge}
                      ${metaBadge}
                    </div>
                    <span class="badge gold">score=${live.combined[idx].toFixed(3)}</span>
                  </div>
                  <div class="step-text">${escapeHtml(step.text)}</div>
                  <div class="subtitle" style="font-family:var(--mono);font-size:11px">
                    semantic=${(bd.semantic_boundary?.[idx] ?? 0).toFixed(2)} |
                    graph=${(bd.graph_centrality?.[idx] ?? 0).toFixed(2)} |
                    structural=${(bd.structural_shift?.[idx] ?? 0).toFixed(2)}
                  </div>
                </div>
              `;
            })
            .join("");
        }
      } else if (activeView === "markdown") {
        panel.innerHTML = `<pre class="code-box">${escapeHtml(buildLiveMarkdown(c, live))}</pre>`;
      } else {
        panel.innerHTML = `<pre class="code-box">${escapeHtml(buildLiveJson(c, live))}</pre>`;
      }

      const abPanel = document.getElementById("ablation-panel");
      if (!c.ablation) {
        abPanel.innerHTML = "";
      } else {
        const ab = c.ablation;
        const abSteps = ab.result.decision_points
          .map(
            (dp) =>
              `<li><strong>[Step ${dp.step_index}]</strong> (score=<code>${dp.score.toFixed(
                3
              )}</code>): ${escapeHtml(dp.text)}</li>`
          )
          .join("");
        abPanel.innerHTML = `
          <div class="ablation-box">
            <div class="step-top">
              <strong>Проверка модульности: <code>remove_scorer("${escapeHtml(
                ab.removed_scorer
              )}")</code></strong>
              <span class="badge">${ab.latency_ms} ms • сжатие ${(
          ab.result.compression_ratio * 100
        ).toFixed(0)}%</span>
            </div>
            <div class="subtitle" style="margin-bottom:6px">
              Оставшиеся модули: <code>${escapeHtml(ab.remaining_scorers.join(", "))}</code>
            </div>
            <ul style="margin:0;padding-left:18px;font-size:13px">${abSteps}</ul>
          </div>
        `;
      }
    }

    function syncControlsUi(live) {
      document.getElementById("ctrl-min-score").value = state.minScore;
      document.getElementById("ctrl-peak-dist").value = state.peakDist;
      document.getElementById("ctrl-w-sem").value = state.wSem;
      document.getElementById("ctrl-w-graph").value = state.wGraph;
      document.getElementById("ctrl-w-struct").value = state.wStruct;

      document.getElementById("val-min-score").textContent = state.minScore.toFixed(2);
      document.getElementById("val-peak-dist").textContent = String(state.peakDist);
      document.getElementById("val-w-sem").textContent = state.wSem.toFixed(2);
      document.getElementById("val-w-graph").textContent = state.wGraph.toFixed(2);
      document.getElementById("val-w-struct").textContent = state.wStruct.toFixed(2);

      document.getElementById("tuning-status").textContent = live.isExactPython
        ? "Активен точный baseline из Python (TraceCompressor + cointegrated/rubert-tiny2)."
        : "Режим интерактивного тюнинга: пики пересчитаны в браузере по реальным оценкам модулей.";
    }

    function renderAll() {
      const c = DATA.cases[activeCaseIdx];
      const live = computeLiveResult(c);
      renderTabs();
      document.getElementById("case-title").textContent = c.title;
      document.getElementById("case-subtitle").textContent = c.subtitle;
      const ratio = live.peaks.length / c.steps.length;
      document.getElementById("case-badges").innerHTML = `
        <span class="badge accent">вход: ${escapeHtml(c.input_mode)}</span>
        <span class="badge gold">${live.peaks.length} / ${c.steps.length} шагов (${(
        ratio * 100
      ).toFixed(0)}%)</span>
        <span class="badge">${c.latency_ms} ms</span>
      `;
      syncControlsUi(live);
      renderChart(c, live);
      renderSteps(c, live);
      renderOutputPanel(c, live);
    }

    document.querySelectorAll(".subtab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeView = btn.dataset.view;
        document
          .querySelectorAll(".subtab-btn")
          .forEach((b) => b.classList.toggle("active", b === btn));
        renderAll();
      });
    });

    document.getElementById("ctrl-min-score").addEventListener("input", (e) => {
      state.minScore = Number(e.target.value);
      renderAll();
    });
    document.getElementById("ctrl-peak-dist").addEventListener("input", (e) => {
      state.peakDist = Number(e.target.value);
      renderAll();
    });
    document.getElementById("ctrl-w-sem").addEventListener("input", (e) => {
      state.wSem = Number(e.target.value);
      renderAll();
    });
    document.getElementById("ctrl-w-graph").addEventListener("input", (e) => {
      state.wGraph = Number(e.target.value);
      renderAll();
    });
    document.getElementById("ctrl-w-struct").addEventListener("input", (e) => {
      state.wStruct = Number(e.target.value);
      renderAll();
    });

    document.getElementById("reset-btn").addEventListener("click", () => {
      state = {
        minScore: BASELINE.min_score,
        peakDist: BASELINE.peak_distance,
        wSem: BASE_W.semantic_boundary ?? 0.5,
        wGraph: BASE_W.graph_centrality ?? 0.3,
        wStruct: BASE_W.structural_shift ?? 0.2,
      };
      renderAll();
    });

    document.getElementById("copy-btn").addEventListener("click", async () => {
      const c = DATA.cases[activeCaseIdx];
      const live = computeLiveResult(c);
      const text =
        activeView === "json" ? buildLiveJson(c, live) : buildLiveMarkdown(c, live);
      try {
        await navigator.clipboard.writeText(text);
        const btn = document.getElementById("copy-btn");
        btn.textContent = "Скопировано!";
        setTimeout(() => {
          btn.textContent = "Копировать вывод";
        }, 1200);
      } catch (_) {}
    });

    renderHeaderAndKpis();
    renderAll();
  </script>
</body>
</html>
"""


def main() -> None:
    report_data = _build_report_data()
    raw_json = json.dumps(report_data, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__REPORT_DATA_JSON__", raw_json)
    OUTPUT_HTML.write_text(html, encoding="utf-8")
    print(f"Generated interactive report at {OUTPUT_HTML} ({len(html)} bytes)")


if __name__ == "__main__":
    main()
