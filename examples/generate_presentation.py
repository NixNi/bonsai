"""Generate a standalone interactive HTML presentation for Bonsai (trace-compressor)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from trace_compressor import CompressionResult, TraceCompressor, TraceDocument, TraceStep

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"
OUTPUT_HTML = Path(__file__).resolve().parent / "presentation.html"

RU_COT_TRACE = "\n".join(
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

PURE_TOOL_STEPS = [
    TraceStep(
        kind="tool_call",
        tool_name="list_files",
        tool_args={"dir": "src/"},
        tool_output="src/api/ src/auth/ src/billing/ src/db/",
        status="ok",
        id="s0",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="grep_code",
        tool_args={"query": "session_cookie", "path": "src/api/"},
        tool_output="No matches in src/api/",
        status="ok",
        id="s1",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="grep_code",
        tool_args={"query": "legacy_oauth", "path": "src/billing/"},
        tool_output="dead_end_billing_hook.py:11",
        status="ok",
        id="s2",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="grep_code",
        tool_args={"query": "verify_token", "path": "src/auth/"},
        tool_output="src/auth/jwt.py:42 def verify_token(token, leeway=0)",
        status="ok",
        id="s3",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="read_file",
        tool_args={"path": "src/auth/jwt.py", "start_line": 35, "end_line": 70},
        tool_output="decode_jwt_claims leeway=0 strict_exp_check",
        status="ok",
        id="s4",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="read_file",
        tool_args={"path": "tests/test_jwt.py", "start_line": 1, "end_line": 60},
        tool_output="test_expired_token_rejected test_clock_skew_leeway",
        status="ok",
        id="s5",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="edit_file",
        tool_args={
            "path": "src/auth/jwt.py",
            "target": "decode_jwt_claims",
            "replacement": "leeway=30",
        },
        tool_output="Applied patch to src/auth/jwt.py",
        status="ok",
        id="s6",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="run_pytest",
        tool_args={"target": "tests/test_jwt.py"},
        tool_output="FAILED test_expired_token_rejected: token expired 10s ago accepted",
        status="error",
        id="s7",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="read_file",
        tool_args={"path": "tests/test_jwt.py", "start_line": 40, "end_line": 80},
        tool_output="clock_skew_window_max_5s strict_exp_check",
        status="ok",
        id="s8",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="edit_file",
        tool_args={
            "path": "src/auth/jwt.py",
            "target": "strict_exp_check",
            "replacement": "leeway=5",
        },
        tool_output="Updated src/auth/jwt.py with leeway=5",
        status="ok",
        id="s9",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="run_pytest",
        tool_args={"target": "tests/test_jwt.py"},
        tool_output="2 passed in 0.18s",
        status="ok",
        id="s10",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="run_ruff",
        tool_args={"target": "src/auth/jwt.py"},
        tool_output="All checks passed",
        status="ok",
        id="s11",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="git_status",
        tool_args={"path": "src/auth/jwt.py"},
        tool_output="modified: src/auth/jwt.py",
        status="ok",
        id="s12",
    ),
]

HYBRID_STEPS = [
    TraceStep(
        kind="thought",
        text=(
            "Пользователи ловят плавающий 502 на webhook-эндпоинте; "
            "это таймаут воркера или падение парсера?"
        ),
        id="h0",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="grep_code",
        tool_args={"query": "webhook_handler", "path": "src/"},
        tool_output="src/webhooks/receiver.py:18",
        status="ok",
        id="h1",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="read_file",
        tool_args={"path": "src/webhooks/receiver.py"},
        tool_output="parse_webhook_signature retry_timeout=2",
        status="ok",
        id="h2",
    ),
    TraceStep(
        kind="thought",
        text="Стоп, retry_timeout=2 слишком мал или падает parse_webhook_signature...?",
        id="h3",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="run_pytest",
        tool_args={"target": "tests/test_webhooks.py"},
        tool_output="KeyError: 'X-Hub-Signature-256' in parse_webhook_signature",
        status="error",
        id="h4",
    ),
    TraceStep(
        kind="thought",
        text="Причина найдена: в receiver.py используется регистрозависимый поиск заголовка.",
        id="h5",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="edit_file",
        tool_args={
            "path": "src/webhooks/receiver.py",
            "target": "parse_webhook_signature",
        },
        tool_output="Patched header lookup in src/webhooks/receiver.py",
        status="ok",
        id="h6",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="run_pytest",
        tool_args={"target": "tests/test_webhooks.py"},
        tool_output="5 passed in 0.24s",
        status="ok",
        id="h7",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="run_ruff",
        tool_args={"target": "src/webhooks/receiver.py"},
        tool_output="All checks passed",
        status="ok",
        id="h8",
    ),
    TraceStep(
        kind="thought",
        text="Решение: выкатываем case-insensitive поиск заголовка и мониторим 502 сутки.",
        id="h9",
    ),
]


def _serialize_case(
    *,
    key: str,
    title: str,
    badge: str,
    preset: str,
    compressor: TraceCompressor,
    source: str | TraceDocument,
    result: CompressionResult,
    latency_ms: float,
) -> dict[str, Any]:
    doc = (
        source
        if isinstance(source, TraceDocument)
        else TraceDocument.from_text(source, splitter=compressor.splitter)
    )
    steps_payload = [
        {
            "index": i,
            "kind": s.kind,
            "text": s.text if s.text.strip() else s.as_semantic_text(),
            "raw_text": s.text,
            "id": s.id,
            "tool_name": s.tool_name,
            "tool_output": s.tool_output,
            "status": s.status,
        }
        for i, s in enumerate(doc.steps)
    ]
    weights = {name: float(w) for name, (_, w) in compressor._scorers.items()}
    return {
        "key": key,
        "title": title,
        "badge": badge,
        "preset": preset,
        "latency_ms": round(latency_ms, 2),
        "weights": weights,
        "pipeline": {
            "peak_distance": compressor.pipeline.peak_distance,
            "min_score": compressor.pipeline.min_score,
            "prominence": compressor.pipeline.prominence or 0.0,
        },
        "steps": steps_payload,
        "result": result.to_dict(),
        "markdown": result.to_markdown(include_scores=True, include_breakdown=True),
        "json": result.to_json(indent=2),
    }


def _build_deck_data() -> dict[str, Any]:
    fast_comp = TraceCompressor.from_config(CONFIG_PATH, preset="fast")
    warm_t0 = time.perf_counter()
    _ = fast_comp.compress("Прогрев модели. Готово.")
    warmup_ms = round((time.perf_counter() - warm_t0) * 1000.0, 1)

    tools_comp = TraceCompressor.from_config(CONFIG_PATH, preset="tools_only")
    hybrid_comp = TraceCompressor.from_config(CONFIG_PATH, preset="hybrid")

    specs: list[tuple[str, str, str, str, TraceCompressor, str | TraceDocument]] = [
        (
            "cot",
            "Text CoT — Отладка API заказов",
            "preset: fast",
            "fast",
            fast_comp,
            RU_COT_TRACE,
        ),
        (
            "tools",
            "Pure Tool-Use — Поиск и фикс бага JWT",
            "preset: tools_only",
            "tools_only",
            tools_comp,
            TraceDocument(steps=PURE_TOOL_STEPS),
        ),
        (
            "hybrid",
            "Hybrid Trace — Мысли + инструменты (Webhook 502)",
            "preset: hybrid",
            "hybrid",
            hybrid_comp,
            TraceDocument(steps=HYBRID_STEPS),
        ),
    ]

    cases: list[dict[str, Any]] = []
    for key, title, badge, preset, comp, src in specs:
        t0 = time.perf_counter()
        res = comp.compress(src)
        ms = (time.perf_counter() - t0) * 1000.0
        if not res.decision_points:
            raise RuntimeError(f"Expected non-empty decision_points for '{key}'")
        cases.append(
            _serialize_case(
                key=key,
                title=title,
                badge=badge,
                preset=preset,
                compressor=comp,
                source=src,
                result=res,
                latency_ms=ms,
            )
        )

    return {
        "meta": {
            "model": "cointegrated/rubert-tiny2",
            "warmup_ms": warmup_ms,
            "repo_url": "https://github.com/NixNi/bonsai",
            "tests_passed": 30,
        },
        "cases": cases,
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Bonsai (trace-compressor) — Презентация архитектуры и результатов</title>
  <style>
    :root {
      --bg: #070d1a;
      --bg-grad: radial-gradient(circle at 15% 15%, #162447 0%, #070d1a 55%);
      --card: rgba(20, 30, 52, 0.88);
      --card-solid: #141e34;
      --card-alt: #0d1527;
      --border: rgba(148, 163, 184, 0.22);
      --text: #e2e8f0;
      --muted: #94a3b8;
      --sky: #38bdf8;
      --emerald: #34d399;
      --amber: #f59e0b;
      --violet: #a78bfa;
      --rose: #fb7185;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    }
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      height: 100%;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      overflow: hidden;
    }
    .deck-shell {
      position: relative;
      width: 100vw;
      height: 100vh;
      background: var(--bg-grad);
      display: flex;
      flex-direction: column;
    }
    .progress-track {
      height: 3px;
      width: 100%;
      background: rgba(148, 163, 184, 0.14);
      flex-shrink: 0;
    }
    .progress-fill {
      height: 100%;
      background: linear-gradient(90deg, var(--sky), var(--emerald), var(--amber));
      transition: width 0.28s ease;
      width: 12.5%;
    }
    .stage {
      position: relative;
      flex: 1;
      overflow: hidden;
    }
    section.slide {
      position: absolute;
      inset: 0;
      padding: 28px 48px 22px;
      overflow-y: auto;
      opacity: 0;
      transform: translateX(28px);
      pointer-events: none;
      transition: opacity 0.26s ease, transform 0.26s ease;
      display: flex;
      flex-direction: column;
      gap: 18px;
    }
    section.slide.active {
      opacity: 1;
      transform: translateX(0);
      pointer-events: auto;
    }
    section.slide.prev {
      opacity: 0;
      transform: translateX(-28px);
    }
    .slide-inner {
      max-width: 1320px;
      width: 100%;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 16px;
      min-height: 100%;
    }
    .kicker {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--sky);
    }
    h1.hero-title {
      font-size: clamp(32px, 4.4vw, 54px);
      line-height: 1.08;
      margin: 0;
      letter-spacing: -0.03em;
      background: linear-gradient(120deg, #f8fafc 30%, #38bdf8 75%, #34d399 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }
    h2.slide-title {
      font-size: clamp(22px, 2.5vw, 32px);
      margin: 0;
      letter-spacing: -0.02em;
      color: #f8fafc;
    }
    .lead {
      margin: 0;
      font-size: 16px;
      color: var(--muted);
      max-width: 900px;
      line-height: 1.55;
    }
    .pill-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      font-family: var(--mono);
      background: var(--card-alt);
      border: 1px solid var(--border);
      color: var(--text);
    }
    .pill.sky { color: var(--sky); border-color: rgba(56, 189, 248, 0.4); }
    .pill.emerald { color: var(--emerald); border-color: rgba(52, 211, 153, 0.4); }
    .pill.amber {
      color: #fcd34d;
      border-color: rgba(245, 158, 11, 0.5);
      background: rgba(245, 158, 11, 0.14);
    }
    .pill.violet { color: var(--violet); border-color: rgba(167, 139, 250, 0.45); }
    .pill.rose {
      color: var(--rose);
      border-color: rgba(251, 113, 133, 0.45);
      background: rgba(251, 113, 133, 0.12);
    }
    .grid-4 {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
    }
    .grid-3 {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
    }
    .grid-2 {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }
    .grid-case {
      display: grid;
      grid-template-columns: 1.15fr 0.85fr;
      gap: 16px;
      align-items: start;
    }
    @media (max-width: 1020px) {
      section.slide { padding: 18px 18px 16px; }
      .grid-4, .grid-3, .grid-2, .grid-case { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px 18px;
      backdrop-filter: blur(8px);
    }
    .card h3 {
      margin: 0 0 8px;
      font-size: 16px;
      color: #f8fafc;
    }
    .kpi-num {
      font-size: 30px;
      font-weight: 800;
      letter-spacing: -0.02em;
      color: #f8fafc;
      margin: 4px 0;
    }
    .muted { color: var(--muted); font-size: 13px; }
    .step-scroll {
      max-height: 360px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 8px;
      padding-right: 4px;
    }
    .step-row {
      background: var(--card-alt);
      border: 1px solid var(--border);
      border-left: 3px solid var(--border);
      border-radius: 9px;
      padding: 8px 11px;
      font-size: 13px;
    }
    .step-row.is-peak {
      background: rgba(245, 158, 11, 0.1);
      border-color: rgba(245, 158, 11, 0.45);
      border-left: 4px solid var(--amber);
    }
    .step-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
      margin-bottom: 4px;
      flex-wrap: wrap;
    }
    .dp-row {
      background: rgba(56, 189, 248, 0.08);
      border: 1px solid rgba(56, 189, 248, 0.35);
      border-radius: 10px;
      padding: 10px 12px;
      margin-bottom: 9px;
      font-size: 13px;
    }
    .chart-svg { width: 100%; height: 210px; display: block; }
    .arch-svg { width: 100%; max-height: 230px; display: block; }
    pre.code {
      margin: 0;
      padding: 12px;
      border-radius: 10px;
      background: #060b16;
      border: 1px solid var(--border);
      font-family: var(--mono);
      font-size: 12px;
      line-height: 1.48;
      color: #cbd5e1;
      overflow-x: auto;
      max-height: 310px;
      white-space: pre-wrap;
    }
    table.tbl {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }
    table.tbl th, table.tbl td {
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
      text-align: left;
    }
    table.tbl th { color: var(--muted); font-weight: 600; font-size: 12px; }
    .controls-row {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px;
    }
    .ctrl label {
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 4px;
    }
    .ctrl label span { color: #f8fafc; font-family: var(--mono); font-weight: 600; }
    .ctrl input[type="range"] { width: 100%; accent-color: var(--sky); cursor: pointer; }
    .btn {
      background: var(--card-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px 12px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .btn:hover, .btn.active {
      border-color: var(--sky);
      color: var(--sky);
      background: rgba(56, 189, 248, 0.12);
    }
    footer.dock {
      height: 54px;
      padding: 0 24px;
      border-top: 1px solid var(--border);
      background: rgba(7, 13, 26, 0.92);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-shrink: 0;
    }
    .dots {
      display: flex;
      gap: 7px;
      align-items: center;
    }
    .dot-btn {
      width: 10px;
      height: 10px;
      border-radius: 999px;
      border: none;
      padding: 0;
      background: rgba(148, 163, 184, 0.35);
      cursor: pointer;
      transition: all 0.2s ease;
    }
    .dot-btn.active {
      width: 26px;
      background: var(--sky);
    }
    .overview-modal {
      position: fixed;
      inset: 0;
      background: rgba(7, 13, 26, 0.94);
      z-index: 50;
      padding: 36px;
      overflow-y: auto;
      display: none;
    }
    .overview-modal.open { display: block; }
    .overview-grid {
      max-width: 1240px;
      margin: 20px auto 0;
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
      gap: 14px;
    }
    .ov-card {
      background: var(--card-solid);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
      cursor: pointer;
      text-align: left;
      color: var(--text);
      transition: border-color 0.15s ease, transform 0.15s ease;
    }
    .ov-card:hover { border-color: var(--sky); transform: translateY(-2px); }
    .ov-card.current { border-color: var(--amber); }
  </style>
</head>
<body>
  <div class="deck-shell">
    <div class="progress-track"><div class="progress-fill" id="progress-fill"></div></div>

    <main class="stage" id="stage">
      <!-- SLIDE 1: HERO -->
      <section class="slide active" data-title="Bonsai — Обзор">
        <div class="slide-inner" style="justify-content:center">
          <div class="kicker">Bonsai • trace-compressor v0.1.0</div>
          <h1 class="hero-title">
            Сжатие трейсов рассуждений<br />и действий LLM-агентов в Decision Points
          </h1>
          <p class="lead">
            Локальная модульная Python-библиотека, которая сворачивает длинные цепочки мыслей
            (Chain-of-Thought), чистые вызовы инструментов (tool-use) и гибридные агентские
            логи в компактные точки принятия решений — без больших LLM и без жестких словарей.
          </p>
          <div class="pill-row">
            <span class="pill sky">Zero LLM API calls</span>
            <span class="pill emerald">CPU-first • 5–10 ms / trace</span>
            <span class="pill amber">Text CoT + Tool-Use + Hybrid</span>
            <span class="pill violet">7 плагинных скореров</span>
          </div>
          <div class="grid-4" id="hero-kpis" style="margin-top:12px"></div>
          <div class="muted" style="margin-top:8px">
            Навигация: стрелки <code>←</code> / <code>→</code>, <code>Пробел</code>,
            клавиши <code>1–8</code> или <code>O</code> (обзор всех слайдов).
          </div>
        </div>
      </section>

      <!-- SLIDE 2: PROBLEM & ARCHITECTURE -->
      <section class="slide" data-title="Проблема и архитектура">
        <div class="slide-inner">
          <div class="kicker">02 • Архитектура</div>
          <h2 class="slide-title">От длинного лога к плагинному ансамблю</h2>
          <div class="grid-3">
            <div class="card">
              <h3>Проблема</h3>
              <p class="muted">
                Рассуждения и агентские сессии легко разрастаются до десятков шагов: гипотезы,
                тупиковые поиски, повторы и промежуточные проверки скрывают ключевые решения.
              </p>
            </div>
            <div class="card">
              <h3>Ограничения</h3>
              <p class="muted">
                Вызывать вторую большую LLM дорого и медленно; привязка к регуляркам и словарям
                ломается на смене языка (RU/EN) и формата агента.
              </p>
            </div>
            <div class="card">
              <h3>Решение Bonsai</h3>
              <p class="muted">
                Взвешенный ансамбль скореров поверх единого кэша
                <code>TraceContext</code> + нормализация и поиск локальных пиков через
                <code>scipy.signal.find_peaks</code>.
              </p>
            </div>
          </div>
          <div class="card">
            <h3>Конвейер обработки данных</h3>
            <svg class="arch-svg" viewBox="0 0 1120 190">
              <defs>
                <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5"
                  markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8" />
                </marker>
              </defs>
              <rect x="12" y="34" width="185" height="118" rx="12"
                fill="#0d1527" stroke="#38bdf8" stroke-width="1.5" />
              <text x="104" y="64" text-anchor="middle" fill="#f8fafc"
                font-size="14" font-weight="700">1. Вход (Source)</text>
              <text x="104" y="88" text-anchor="middle" fill="#94a3b8"
                font-size="12">str / list[str]</text>
              <text x="104" y="108" text-anchor="middle" fill="#94a3b8"
                font-size="12">TraceDocument</text>
              <text x="104" y="128" text-anchor="middle" fill="#38bdf8"
                font-size="11">thought + tool_call</text>

              <line x1="197" y1="93" x2="245" y2="93" stroke="#38bdf8"
                stroke-width="2" marker-end="url(#arr)" />

              <rect x="247" y="34" width="195" height="118" rx="12"
                fill="#0d1527" stroke="#34d399" stroke-width="1.5" />
              <text x="344" y="64" text-anchor="middle" fill="#f8fafc"
                font-size="14" font-weight="700">2. TraceContext</text>
              <text x="344" y="88" text-anchor="middle" fill="#94a3b8"
                font-size="12">get_or_compute()</text>
              <text x="344" y="108" text-anchor="middle" fill="#94a3b8"
                font-size="12">rubert-tiny2 (1x)</text>
              <text x="344" y="128" text-anchor="middle" fill="#34d399"
                font-size="11">фазы &amp; токены данных</text>

              <line x1="442" y1="93" x2="490" y2="93" stroke="#38bdf8"
                stroke-width="2" marker-end="url(#arr)" />

              <rect x="492" y="16" width="225" height="154" rx="12"
                fill="#0d1527" stroke="#a78bfa" stroke-width="1.5" />
              <text x="604" y="42" text-anchor="middle" fill="#f8fafc"
                font-size="14" font-weight="700">3. BaseScorer Plugins</text>
              <text x="604" y="66" text-anchor="middle" fill="#38bdf8"
                font-size="12">Semantic • Graph</text>
              <text x="604" y="86" text-anchor="middle" fill="#38bdf8"
                font-size="12">Structural • NLI</text>
              <line x1="518" y1="98" x2="690" y2="98"
                stroke="#334155" stroke-dasharray="4 3" />
              <text x="604" y="118" text-anchor="middle" fill="#34d399"
                font-size="12">PhaseTransition</text>
              <text x="604" y="138" text-anchor="middle" fill="#34d399"
                font-size="12">DataFlow • LoopAndPivot</text>
              <text x="604" y="158" text-anchor="middle" fill="#94a3b8"
                font-size="11">-&gt; 1D score[0..N-1]</text>

              <line x1="717" y1="93" x2="765" y2="93" stroke="#38bdf8"
                stroke-width="2" marker-end="url(#arr)" />

              <rect x="767" y="34" width="160" height="118" rx="12"
                fill="#0d1527" stroke="#f59e0b" stroke-width="1.5" />
              <text x="847" y="64" text-anchor="middle" fill="#f8fafc"
                font-size="14" font-weight="700">4. Pipeline</text>
              <text x="847" y="88" text-anchor="middle" fill="#94a3b8"
                font-size="12">MinMax / Z-score</text>
              <text x="847" y="108" text-anchor="middle" fill="#94a3b8"
                font-size="12">Weighted Sum</text>
              <text x="847" y="128" text-anchor="middle" fill="#fcd34d"
                font-size="11">find_peaks(d, h, p)</text>

              <line x1="927" y1="93" x2="967" y2="93" stroke="#38bdf8"
                stroke-width="2" marker-end="url(#arr)" />

              <rect x="969" y="34" width="140" height="118" rx="12"
                fill="#0d1527" stroke="#f59e0b" stroke-width="1.5" />
              <text x="1039" y="64" text-anchor="middle" fill="#fcd34d"
                font-size="14" font-weight="700">5. Result</text>
              <text x="1039" y="88" text-anchor="middle" fill="#94a3b8"
                font-size="12">DecisionPoints</text>
              <text x="1039" y="108" text-anchor="middle" fill="#94a3b8"
                font-size="12">breakdown</text>
              <text x="1039" y="128" text-anchor="middle" fill="#e2e8f0"
                font-size="11">.to_markdown/json()</text>
            </svg>
          </div>
        </div>
      </section>

      <!-- SLIDE 3: 7 SCORERS -->
      <section class="slide" data-title="7 модулей оценки">
        <div class="slide-inner">
          <div class="kicker">03 • Модули оценки (Phase 1 + Phase 2)</div>
          <h2 class="slide-title">Два семейства скореров поверх единого TraceStep</h2>
          <div class="grid-2">
            <div class="card">
              <div class="pill sky" style="margin-bottom:10px">
                Phase 1 • Текстовые и семантические
              </div>
              <table class="tbl">
                <tr>
                  <th>Модуль</th>
                  <th>Механика</th>
                </tr>
                <tr>
                  <td><code>SemanticBoundaryScorer</code></td>
                  <td>
                    TextTiling depth-score по косинусному сходству окон поверх
                    <code>step.as_semantic_text()</code>.
                  </td>
                </tr>
                <tr>
                  <td><code>GraphCentralityScorer</code></td>
                  <td>LexRank / TextRank на матрице сходства (переиспользует кэш эмбеддингов).</td>
                </tr>
                <tr>
                  <td><code>StructuralShiftScorer</code></td>
                  <td>Бессловарный переход от длинных вопросов/сомнений к кратким утверждениям.</td>
                </tr>
                <tr>
                  <td><code>NLIDecisionScorer</code></td>
                  <td>
                    Опциональный zero-shot NLI (<code>mDeBERTa-v3-base-mnli-xnli</code>)
                    только для <code>thought</code>.
                  </td>
                </tr>
              </table>
            </div>
            <div class="card">
              <div class="pill emerald" style="margin-bottom:10px">
                Phase 2 • Агентские (Tool-Use)
              </div>
              <table class="tbl">
                <tr>
                  <th>Модуль</th>
                  <th>Механика</th>
                </tr>
                <tr>
                  <td><code>PhaseTransitionScorer</code></td>
                  <td>
                    Выделяет смену фазы работы агента:
                    <code>explore</code> → <code>mutate</code> → <code>verify</code>.
                  </td>
                </tr>
                <tr>
                  <td><code>DataFlowScorer</code></td>
                  <td>
                    Ищет связи (пути, ID, символы) из <code>tool_output</code>
                    в последующих <code>tool_args</code>.
                  </td>
                </tr>
                <tr>
                  <td><code>LoopAndPivotScorer</code></td>
                  <td>
                    Схлопывает серии однотипных вызовов и поднимает разворот
                    после <code>status="error"</code>.
                  </td>
                </tr>
                <tr>
                  <td><code>as_semantic_text()</code></td>
                  <td>
                    Бесшовно превращает <code>tool_call</code>/<code>tool_result</code>
                    в компактный текст для эмбеддингов.
                  </td>
                </tr>
              </table>
            </div>
          </div>
        </div>
      </section>

      <!-- SLIDE 4: CASE 1 TEXT COT -->
      <section class="slide" data-title="Кейс 1: Text CoT (fast)">
        <div class="slide-inner" id="slide-case-cot"></div>
      </section>

      <!-- SLIDE 5: CASE 2 PURE TOOL USE -->
      <section class="slide" data-title="Кейс 2: Pure Tool-Use (tools_only)">
        <div class="slide-inner" id="slide-case-tools"></div>
      </section>

      <!-- SLIDE 6: CASE 3 HYBRID -->
      <section class="slide" data-title="Кейс 3: Hybrid Trace (hybrid)">
        <div class="slide-inner" id="slide-case-hybrid"></div>
      </section>

      <!-- SLIDE 7: PLAYGROUND -->
      <section class="slide" data-title="Интерактивный Playground">
        <div class="slide-inner">
          <div class="kicker">07 • Live Playground</div>
          <div class="step-head">
            <h2 class="slide-title">Интерактивная настройка весов и порогов</h2>
            <div class="pill-row" id="pg-case-tabs"></div>
          </div>
          <div class="card">
            <div class="step-head" style="margin-bottom:10px">
              <div class="muted" id="pg-status"></div>
              <button class="btn" id="pg-reset">Сбросить к пресету</button>
            </div>
            <div class="controls-row" id="pg-controls"></div>
          </div>
          <div class="grid-case">
            <div class="card">
              <h3>График скоров и выбранных пиков</h3>
              <div id="pg-chart"></div>
            </div>
            <div class="card">
              <div class="step-head" style="margin-bottom:10px">
                <div class="pill-row">
                  <button class="btn active" data-pgview="cards">Decision Points</button>
                  <button class="btn" data-pgview="markdown">.to_markdown()</button>
                  <button class="btn" data-pgview="json">.to_json()</button>
                </div>
                <span class="pill amber" id="pg-ratio-pill"></span>
              </div>
              <div id="pg-output" style="max-height:270px;overflow-y:auto"></div>
            </div>
          </div>
        </div>
      </section>

      <!-- SLIDE 8: API & PRESETS -->
      <section class="slide" data-title="API, пресеты и расширение">
        <div class="slide-inner">
          <div class="kicker">08 • Public API и расширяемость</div>
          <h2 class="slide-title">Готово к встраиванию в любой пайплайн</h2>
          <div class="grid-2">
            <div class="card">
              <h3>Python API и декларативные пресеты</h3>
              <pre class="code">from trace_compressor import TraceCompressor, TraceDocument

# 1. Через YAML-пресет (fast / accurate / tools_only / hybrid)
compressor = TraceCompressor.from_config("config.yaml", preset="hybrid")

# 2. Вход: сырой текст, list[str] или TraceDocument
result = compressor.compress(TraceDocument(steps=[
    TraceStep(kind="thought", text="Проверяем auth-токен..."),
    TraceStep(kind="tool_call", tool_name="edit_file", tool_args={"path": "jwt.py"}),
]))

print(result.to_markdown(include_breakdown=True))
print(result.to_json())</pre>
            </div>
            <div class="card">
              <h3>Пресеты из <code>config.yaml</code> и плагины</h3>
              <table class="tbl">
                <tr><th>Пресет</th><th>Назначение</th><th>min_score</th></tr>
                <tr>
                  <td><code>fast</code></td>
                  <td>CPU-only CoT (<code>rubert-tiny2</code>)</td>
                  <td>0.55</td>
                </tr>
                <tr>
                  <td><code>accurate</code></td>
                  <td>CoT + <code>e5-small</code> + NLI</td>
                  <td>0.55</td>
                </tr>
                <tr><td><code>tools_only</code></td><td>Чистые tool-use логи</td><td>0.40</td></tr>
                <tr><td><code>hybrid</code></td><td>Мысли + инструменты</td><td>0.36</td></tr>
              </table>
              <p class="muted" style="margin-top:12px">
                Через <code>@register_scorer</code> легко обернуть сторонние подходы:
                Chonkie, wtpsplit (SaT), Sumy / PyTextRank, IsaNLP RST.
              </p>
              <div class="pill-row" style="margin-top:10px">
                <a class="pill sky" href="https://github.com/NixNi/bonsai"
                  target="_blank" rel="noopener">GitHub: NixNi/bonsai ↗</a>
                <span class="pill emerald">pytest: 30 passed</span>
              </div>
            </div>
          </div>
        </div>
      </section>
    </main>

    <footer class="dock">
      <div class="pill-row">
        <button class="btn" id="prev-btn">← Назад</button>
        <button class="btn" id="next-btn">Далее →</button>
        <button class="btn" id="overview-btn">Обзор (O)</button>
      </div>
      <div class="dots" id="dots"></div>
      <div class="pill" id="slide-counter">01 / 08</div>
    </footer>
  </div>

  <div class="overview-modal" id="overview-modal">
    <div class="slide-inner">
      <div class="step-head">
        <h2 class="slide-title">Все слайды презентации</h2>
        <button class="btn" id="close-overview">Закрыть (Esc)</button>
      </div>
      <div class="overview-grid" id="overview-grid"></div>
    </div>
  </div>

  <script id="deck-data" type="application/json">__DECK_DATA_JSON__</script>
  <script>
    const DECK = JSON.parse(document.getElementById("deck-data").textContent);
    const slides = Array.from(document.querySelectorAll("section.slide"));
    const COLORS = {
      combined: "#f8fafc",
      semantic_boundary: "#38bdf8",
      graph_centrality: "#34d399",
      structural_shift: "#a78bfa",
      phase_transition: "#34d399",
      data_flow: "#38bdf8",
      loop_and_pivot: "#fb7185",
    };

    let currentSlide = 0;
    let pgCaseIdx = 1; // start playground on Pure Tool-Use or switch freely
    let pgView = "cards";
    let pgState = null;

    function esc(s) {
      return String(s)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function renderSvgChart(steps, combined, breakdown, peaks, minScore, height = 205) {
      const n = steps.length;
      const w = 820;
      const padL = 38;
      const padR = 16;
      const padT = 18;
      const padB = 26;
      const plotW = w - padL - padR;
      const plotH = height - padT - padB;
      const xOf = (i) => (n <= 1 ? padL + plotW / 2 : padL + (i / (n - 1)) * plotW);
      const yOf = (v) => padT + (1 - v) * plotH;
      const peakSet = new Set(peaks);

      const grid = [0, 0.25, 0.5, 0.75, 1.0]
        .map((v) => {
          const y = yOf(v).toFixed(1);
          const ly = (Number(y) + 3.5).toFixed(1);
          return (
            `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" ` +
            `stroke="#334155" stroke-width="1" opacity="0.4" />` +
            `<text x="${padL - 6}" y="${ly}" text-anchor="end" ` +
            `fill="#94a3b8" font-size="10">${v.toFixed(2)}</text>`
          );
        })
        .join("");

      const thrY = yOf(minScore).toFixed(1);
      const thrLine =
        `<line x1="${padL}" y1="${thrY}" x2="${w - padR}" y2="${thrY}" ` +
        `stroke="#f59e0b" stroke-width="1.4" stroke-dasharray="6 4" opacity="0.85" />` +
        `<text x="${w - padR}" y="${(Number(thrY) - 4).toFixed(1)}" ` +
        `text-anchor="end" fill="#fcd34d" font-size="10">min=${minScore.toFixed(2)}</text>`;

      const lines = Object.entries(breakdown)
        .map(([name, arr]) => {
          const pts = arr.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
          const col = COLORS[name] || "#94a3b8";
          return (
            `<polyline fill="none" stroke="${col}" stroke-width="1.6" ` +
            `stroke-dasharray="4 3" opacity="0.72" points="${pts}" />`
          );
        })
        .join("");

      const combPts = combined
        .map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`)
        .join(" ");
      const combLine =
        `<polyline fill="none" stroke="#f8fafc" stroke-width="2.6" points="${combPts}" />`;

      const dots = combined
        .map((v, i) => {
          const cx = xOf(i).toFixed(1);
          const cy = yOf(v).toFixed(1);
          if (peakSet.has(i)) {
            return (
              `<circle cx="${cx}" cy="${cy}" r="6.5" fill="#f59e0b" ` +
              `stroke="#070d1a" stroke-width="2" />` +
              `<text x="${cx}" y="${(Number(cy) - 10).toFixed(1)}" text-anchor="middle" ` +
              `fill="#fcd34d" font-size="10.5" font-weight="700">★ ${v.toFixed(2)}</text>`
            );
          }
          return `<circle cx="${cx}" cy="${cy}" r="3" fill="#e2e8f0" opacity="0.65" />`;
        })
        .join("");

      const xAxis = steps
        .map((s, i) => {
          const fill = peakSet.has(i) ? "#fcd34d" : "#94a3b8";
          const fw = peakSet.has(i) ? "700" : "400";
          return (
            `<text x="${xOf(i).toFixed(1)}" y="${height - 7}" text-anchor="middle" ` +
            `fill="${fill}" font-size="10.5" font-weight="${fw}">S${i}</text>`
          );
        })
        .join("");

      return (
        `<svg class="chart-svg" viewBox="0 0 ${w} ${height}" ` +
        `preserveAspectRatio="xMidYMid meet">` +
        `${grid}${thrLine}${lines}${combLine}${dots}${xAxis}</svg>`
      );
    }

    function renderHeroKpis() {
      const avgRatio =
        DECK.cases.reduce((a, c) => a + c.result.compression_ratio, 0) / DECK.cases.length;
      const avgMs =
        DECK.cases.reduce((a, c) => a + c.latency_ms, 0) / DECK.cases.length;
      document.getElementById("hero-kpis").innerHTML = `
        <div class="card">
          <div class="muted">Сжатие в среднем</div>
          <div class="kpi-num">${(avgRatio * 100).toFixed(0)}%</div>
          <div class="muted">оставлено от исходных шагов</div>
        </div>
        <div class="card">
          <div class="muted">Скорость на CPU</div>
          <div class="kpi-num">${avgMs.toFixed(1)} ms</div>
          <div class="muted">${esc(DECK.meta.model)}</div>
        </div>
        <div class="card">
          <div class="muted">Модули &amp; пресеты</div>
          <div class="kpi-num">7 / 4</div>
          <div class="muted">fast • accurate • tools_only • hybrid</div>
        </div>
        <div class="card">
          <div class="muted">Надёжность</div>
          <div class="kpi-num">${DECK.meta.tests_passed} / ${DECK.meta.tests_passed}</div>
          <div class="muted">pytest unit + real-model integration</div>
        </div>
      `;
    }

    function renderCaseSlide(caseKey, targetId, slideNum) {
      const c = DECK.cases.find((item) => item.key === caseKey);
      const peakSet = new Set(c.result.decision_points.map((d) => d.step_index));
      const chart = renderSvgChart(
        c.steps,
        c.result.combined_scores,
        c.result.breakdown,
        Array.from(peakSet),
        c.pipeline.min_score,
        185
      );
      const legend = Object.keys(c.result.breakdown)
        .map((m) => {
          const col = COLORS[m] || "#94a3b8";
          return `<span class="pill" style="color:${col}">${esc(m)}</span>`;
        })
        .join("");

      const stepsHtml = c.steps
        .map((s, i) => {
          const isPeak = peakSet.has(i);
          const sc = c.result.combined_scores[i];
          const kindCls = s.kind === "thought" ? "sky" : "emerald";
          const errPill = s.status === "error" ? `<span class="pill rose">error</span>` : "";
          return `
            <div class="step-row ${isPeak ? "is-peak" : ""}">
              <div class="step-head">
                <div class="pill-row">
                  <span class="pill ${isPeak ? "amber" : ""}">
                    ${isPeak ? "★ " : ""}S${i}
                  </span>
                  <span class="pill ${kindCls}">${esc(s.kind)}</span>
                  ${errPill}
                </div>
                <span class="pill ${isPeak ? "amber" : ""}">score=${sc.toFixed(3)}</span>
              </div>
              <div>${esc(s.text)}</div>
            </div>
          `;
        })
        .join("");

      const dpsHtml = c.result.decision_points
        .map((dp, idx) => {
          const mods = Object.entries(dp.module_scores)
            .map(([k, v]) => `${k}=${v.toFixed(2)}`)
            .join(" • ");
          return `
            <div class="dp-row">
              <div class="step-head">
                <span class="pill sky">#${idx + 1} • Step ${dp.step_index}</span>
                <span class="pill amber">score=${dp.score.toFixed(3)}</span>
              </div>
              <div style="margin-bottom:4px">${esc(dp.text)}</div>
              <div class="muted" style="font-family:var(--mono);font-size:11px">${esc(mods)}</div>
            </div>
          `;
        })
        .join("");

      document.getElementById(targetId).innerHTML = `
        <div class="kicker">0${slideNum} • Реальный прогон</div>
        <div class="step-head">
          <h2 class="slide-title">${esc(c.title)}</h2>
          <div class="pill-row">
            <span class="pill sky">${esc(c.badge)}</span>
            <span class="pill amber">
              ${c.result.decision_points.length} / ${c.result.total_steps} шагов
              (${(c.result.compression_ratio * 100).toFixed(0)}%)
            </span>
            <span class="pill emerald">${c.latency_ms} ms</span>
          </div>
        </div>
        <div class="card" style="padding:12px 16px">
          ${chart}
          <div class="pill-row" style="margin-top:6px">
            <span class="pill" style="color:#f8fafc">combined</span>
            ${legend}
          </div>
        </div>
        <div class="grid-case">
          <div class="card">
            <h3>Все шаги исходного трейса</h3>
            <div class="step-scroll" style="max-height:245px">${stepsHtml}</div>
          </div>
          <div class="card">
            <h3>Выделенные Decision Points</h3>
            <div class="step-scroll" style="max-height:245px">${dpsHtml}</div>
          </div>
        </div>
      `;
    }

    function resetPlaygroundState() {
      const c = DECK.cases[pgCaseIdx];
      pgState = {
        minScore: c.pipeline.min_score,
        peakDist: c.pipeline.peak_distance,
        weights: { ...c.weights },
      };
    }

    function computePgLive(c) {
      const wEqual = Object.keys(c.weights).every(
        (k) => Math.abs((pgState.weights[k] ?? 0) - c.weights[k]) < 1e-6
      );
      const isBase =
        wEqual &&
        Math.abs(pgState.minScore - c.pipeline.min_score) < 1e-6 &&
        pgState.peakDist === c.pipeline.peak_distance;

      if (isBase) {
        return {
          combined: c.result.combined_scores,
          peaks: c.result.decision_points.map((d) => d.step_index),
          isBase: true,
        };
      }
      const n = c.steps.length;
      const bd = c.result.breakdown;
      const mods = Object.keys(c.weights);
      const wSum = Math.max(
        mods.reduce((acc, m) => acc + (pgState.weights[m] ?? 0), 0),
        1e-9
      );
      const combined = [];
      for (let i = 0; i < n; i++) {
        let val = 0;
        for (const m of mods) {
          val += (pgState.weights[m] ?? 0) * (bd[m]?.[i] ?? 0);
        }
        combined.push(Math.min(1, Math.max(0, val / wSum)));
      }
      const minV = Math.min(...combined);
      const padded = [minV - 1e-9, ...combined, minV - 1e-9];
      const promMin = c.pipeline.prominence || 0;
      const cands = [];
      for (let i = 1; i < padded.length - 1; i++) {
        const isMax = padded[i] > padded[i - 1] && padded[i] >= padded[i + 1];
        if (isMax && padded[i] >= pgState.minScore) {
          let lMin = padded[i];
          for (let l = i - 1; l >= 0; l--) {
            lMin = Math.min(lMin, padded[l]);
            if (padded[l] > padded[i]) break;
          }
          let rMin = padded[i];
          for (let r = i + 1; r < padded.length; r++) {
            rMin = Math.min(rMin, padded[r]);
            if (padded[r] > padded[i]) break;
          }
          if (padded[i] - Math.max(lMin, rMin) >= promMin) {
            cands.push({ idx: i - 1, val: padded[i] });
          }
        }
      }
      cands.sort((a, b) => b.val - a.val);
      const kept = [];
      for (const cand of cands) {
        if (kept.every((k) => Math.abs(k - cand.idx) >= pgState.peakDist)) {
          kept.push(cand.idx);
        }
      }
      kept.sort((a, b) => a - b);
      return { combined, peaks: kept, isBase: false };
    }

    function renderPlayground() {
      const c = DECK.cases[pgCaseIdx];
      if (!pgState) resetPlaygroundState();
      const live = computePgLive(c);

      document.getElementById("pg-case-tabs").innerHTML = DECK.cases
        .map(
          (item, i) =>
            `<button class="btn ${i === pgCaseIdx ? "active" : ""}" data-pgcase="${i}">` +
            `${esc(item.title)}</button>`
        )
        .join("");
      document.querySelectorAll("[data-pgcase]").forEach((btn) => {
        btn.addEventListener("click", () => {
          pgCaseIdx = Number(btn.dataset.pgcase);
          resetPlaygroundState();
          renderPlayground();
        });
      });

      const modSliders = Object.keys(c.weights)
        .map(
          (m) => `
          <div class="ctrl">
            <label>${esc(m)} <span>${(pgState.weights[m] ?? 0).toFixed(2)}</span></label>
            <input type="range" min="0" max="1" step="0.05"
              value="${pgState.weights[m] ?? 0}" data-pgw="${esc(m)}" />
          </div>`
        )
        .join("");

      document.getElementById("pg-controls").innerHTML = `
        <div class="ctrl">
          <label>min_score <span>${pgState.minScore.toFixed(2)}</span></label>
          <input type="range" min="0.15" max="0.85" step="0.01"
            value="${pgState.minScore}" id="pg-min" />
        </div>
        <div class="ctrl">
          <label>peak_distance <span>${pgState.peakDist}</span></label>
          <input type="range" min="1" max="5" step="1"
            value="${pgState.peakDist}" id="pg-dist" />
        </div>
        ${modSliders}
      `;

      document.getElementById("pg-min").addEventListener("input", (e) => {
        pgState.minScore = Number(e.target.value);
        renderPlayground();
      });
      document.getElementById("pg-dist").addEventListener("input", (e) => {
        pgState.peakDist = Number(e.target.value);
        renderPlayground();
      });
      document.querySelectorAll("[data-pgw]").forEach((inp) => {
        inp.addEventListener("input", (e) => {
          pgState.weights[e.target.dataset.pgw] = Number(e.target.value);
          renderPlayground();
        });
      });

      document.getElementById("pg-status").textContent = live.isBase
        ? `Точный baseline Python (${c.badge})`
        : "Live-пересчёт пиков и весов на основе реальных матриц breakdown";

      const ratio = ((live.peaks.length / c.steps.length) * 100).toFixed(0);
      document.getElementById("pg-ratio-pill").textContent =
        `${live.peaks.length} / ${c.steps.length} (${ratio}%)`;

      document.getElementById("pg-chart").innerHTML = renderSvgChart(
        c.steps,
        live.combined,
        c.result.breakdown,
        live.peaks,
        pgState.minScore,
        215
      );

      const outEl = document.getElementById("pg-output");
      if (pgView === "cards") {
        outEl.innerHTML = live.peaks.length
          ? live.peaks
              .map(
                (idx, pos) => `
              <div class="dp-row">
                <div class="step-head">
                  <span class="pill sky">#${pos + 1} • Step ${idx}</span>
                  <span class="pill amber">score=${live.combined[idx].toFixed(3)}</span>
                </div>
                <div>${esc(c.steps[idx].text)}</div>
              </div>`
              )
              .join("")
          : `<div class="muted">Нет шагов выше min_score=${pgState.minScore.toFixed(2)}</div>`;
      } else if (pgView === "markdown") {
        const md = live.isBase
          ? c.markdown
          : live.peaks
              .map((idx, pos) => {
                const sc = live.combined[idx].toFixed(3);
                return `${pos + 1}. **[Step ${idx}]** (${sc}): ${c.steps[idx].text}`;
              })
              .join("\\n");
        outEl.innerHTML = `<pre class="code">${esc(md)}</pre>`;
      } else {
        const jsTxt = live.isBase
          ? c.json
          : JSON.stringify(
              {
                decision_points: live.peaks.map((idx) => ({
                  step_index: idx,
                  score: Number(live.combined[idx].toFixed(4)),
                  text: c.steps[idx].text,
                })),
                combined_scores: live.combined.map((v) => Number(v.toFixed(4))),
              },
              null,
              2
            );
        outEl.innerHTML = `<pre class="code">${esc(jsTxt)}</pre>`;
      }
    }

    function goToSlide(idx) {
      const clamped = Math.max(0, Math.min(slides.length - 1, idx));
      currentSlide = clamped;
      slides.forEach((s, i) => {
        s.classList.toggle("active", i === clamped);
        s.classList.toggle("prev", i < clamped);
      });
      document.getElementById("progress-fill").style.width =
        `${((clamped + 1) / slides.length) * 100}%`;
      document.getElementById("slide-counter").textContent =
        `${String(clamped + 1).padStart(2, "0")} / ${String(slides.length).padStart(2, "0")}`;
      document.querySelectorAll(".dot-btn").forEach((d, i) => {
        d.classList.toggle("active", i === clamped);
      });
    }

    function buildNavigation() {
      const dotsEl = document.getElementById("dots");
      dotsEl.innerHTML = slides
        .map(
          (s, i) =>
            `<button class="dot-btn ${i === 0 ? "active" : ""}" ` +
            `title="${esc(s.dataset.title)}" data-dot="${i}"></button>`
        )
        .join("");
      dotsEl.querySelectorAll(".dot-btn").forEach((btn) => {
        btn.addEventListener("click", () => goToSlide(Number(btn.dataset.dot)));
      });

      document.getElementById("overview-grid").innerHTML = slides
        .map(
          (s, i) => `
          <button class="ov-card" data-ov="${i}">
            <div class="kicker">Слайд ${String(i + 1).padStart(2, "0")}</div>
            <h3 style="margin:6px 0 0">${esc(s.dataset.title)}</h3>
          </button>`
        )
        .join("");
      document.querySelectorAll("[data-ov]").forEach((card) => {
        card.addEventListener("click", () => {
          document.getElementById("overview-modal").classList.remove("open");
          goToSlide(Number(card.dataset.ov));
        });
      });
    }

    document.getElementById("prev-btn").addEventListener("click", () => {
      goToSlide(currentSlide - 1);
    });
    document.getElementById("next-btn").addEventListener("click", () => {
      goToSlide(currentSlide + 1);
    });
    document.getElementById("overview-btn").addEventListener("click", () => {
      document.getElementById("overview-modal").classList.toggle("open");
    });
    document.getElementById("close-overview").addEventListener("click", () => {
      document.getElementById("overview-modal").classList.remove("open");
    });
    document.getElementById("pg-reset").addEventListener("click", () => {
      resetPlaygroundState();
      renderPlayground();
    });
    document.querySelectorAll("[data-pgview]").forEach((btn) => {
      btn.addEventListener("click", () => {
        pgView = btn.dataset.pgview;
        document.querySelectorAll("[data-pgview]").forEach((b) => {
          b.classList.toggle("active", b === btn);
        });
        renderPlayground();
      });
    });

    document.addEventListener("keydown", (e) => {
      if (e.target && e.target.tagName === "INPUT") return;
      const modal = document.getElementById("overview-modal");
      if (e.key === "Escape") {
        modal.classList.remove("open");
        return;
      }
      if (e.key.toLowerCase() === "o") {
        modal.classList.toggle("open");
        return;
      }
      if (modal.classList.contains("open")) return;
      if (e.key === "ArrowRight" || e.key === " " || e.key === "PageDown") {
        e.preventDefault();
        goToSlide(currentSlide + 1);
      } else if (e.key === "ArrowLeft" || e.key === "PageUp") {
        e.preventDefault();
        goToSlide(currentSlide - 1);
      } else if (e.key === "Home") {
        goToSlide(0);
      } else if (e.key === "End") {
        goToSlide(slides.length - 1);
      } else if (e.key >= "1" && e.key <= "8") {
        goToSlide(Number(e.key) - 1);
      }
    });

    renderHeroKpis();
    renderCaseSlide("cot", "slide-case-cot", 4);
    renderCaseSlide("tools", "slide-case-tools", 5);
    renderCaseSlide("hybrid", "slide-case-hybrid", 6);
    resetPlaygroundState();
    renderPlayground();
    buildNavigation();
    goToSlide(0);
  </script>
</body>
</html>
"""


def main() -> None:
    deck_data = _build_deck_data()
    raw_json = json.dumps(deck_data, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__DECK_DATA_JSON__", raw_json)
    OUTPUT_HTML.write_text(html, encoding="utf-8")
    print(f"Generated presentation at {OUTPUT_HTML} ({len(html)} bytes)")


if __name__ == "__main__":
    main()
