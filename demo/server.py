"""Zero-dependency local HTTP demo server and CLI for Bonsai TraceCompressor."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any
import webbrowser

import yaml

from trace_compressor import TraceCompressor, TraceDocument, TraceStep

_UI_PATH = Path(__file__).resolve().with_name("index.html")
_TRACE_STEP_FIELDS = frozenset(
    {
        "text",
        "id",
        "metadata",
        "kind",
        "tool_name",
        "tool_args",
        "tool_output",
        "status",
    }
)


@dataclass(frozen=True)
class DemoSample:
    """Built-in sample trace for quick exploration in the web UI."""

    key: str
    title: str
    preset: str
    format: str
    payload: str


_BUILTIN_SAMPLES: tuple[DemoSample, ...] = (
    DemoSample(
        key="ru_cot",
        title="RU CoT — PostgreSQL / RabbitMQ",
        preset="fast",
        format="text",
        payload="\n".join(
            [
                "Пользователь жалуется на рост задержек API в сервисе заказов после утреннего релиза.",
                "Сначала кажется, что проблема связана с нехваткой памяти в контейнерах Kubernetes, но метрики RSS выглядят стабильно?",
                "Может быть, деградировал внешний шлюз оплаты или увеличился размер JSON-ответов?",
                "Давайте посмотрим на профилирование базы данных и пул соединений PostgreSQL: там видны долгие ожидания блокировок на таблице orders.",
                "Оказывается, новая миграция добавила синхронный триггер аудита, который блокирует каждую транзакцию оформления заказа!",
                "Как можно быстро устранить проблему без потери аудита и без длительного простоя?",
                "Но партиционирование потребует новой миграции и блокировки таблицы на проде, что сейчас слишком рискованно.",
                "Принимаем решение: отключаем синхронный триггер и переносим запись событий аудита в асинхронный воркер через RabbitMQ.",
                "После внедрения этого изменения нужно сразу проверить p99 задержку эндпоинта POST /orders.",
            ]
        ),
    ),
    DemoSample(
        key="en_cot",
        title="EN CoT — Prefix Sums",
        preset="fast",
        format="text",
        payload="\n".join(
            [
                "We need to find the longest subarray whose sum equals k when negative integers may appear.",
                "Wait, does a standard sliding window work reliably if negative numbers are present?",
                "No, negative integers break monotonicity so shrinking the left pointer misses valid subarrays!",
                "Let us pivot to prefix sums instead of a sliding window.",
                "Let me think.",
                "Store prefix_sum counts in a hash map so lookup of (current_sum - k) takes O(1) time.",
                "Initialize the hash map with {0: 1} to handle subarrays starting at index 0.",
                "Final decision: implement single-pass O(N) prefix-sum hash map and validate negative edge cases.",
            ]
        ),
    ),
    DemoSample(
        key="zh_cot",
        title="ZH CoT — Redis 缓存雪崩",
        preset="fast",
        format="text",
        payload="\n".join(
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
        ),
    ),
    DemoSample(
        key="tools_jwt",
        title="Tools — JWT Fix + Tests",
        preset="tools_only",
        format="json",
        payload=json.dumps(
            {
                "metadata": {"source": "builtin_demo", "mode": "tools_only"},
                "steps": [
                    {
                        "kind": "tool_call",
                        "tool_name": "list_files",
                        "tool_args": {"dir": "src/"},
                        "tool_output": "src/api/ src/auth/",
                    },
                    {
                        "kind": "tool_call",
                        "tool_name": "grep_code",
                        "tool_args": {"q": "dead_token", "path": "src/api/"},
                        "tool_output": "No matches",
                    },
                    {
                        "kind": "tool_call",
                        "tool_name": "grep_code",
                        "tool_args": {"q": "verify_jwt", "path": "src/auth/"},
                        "tool_output": "src/auth/jwt.py:42 def verify_jwt(leeway=0)",
                    },
                    {
                        "kind": "tool_call",
                        "tool_name": "read_file",
                        "tool_args": {"path": "src/auth/jwt.py"},
                        "tool_output": "strict_exp_check leeway=0",
                    },
                    {
                        "kind": "tool_call",
                        "tool_name": "edit_file",
                        "tool_args": {
                            "path": "src/auth/jwt.py",
                            "target": "leeway=0",
                            "replacement": "leeway=5",
                        },
                        "tool_output": "Updated jwt.py",
                    },
                    {
                        "kind": "tool_call",
                        "tool_name": "run_pytest",
                        "tool_args": {"target": "tests/test_jwt.py"},
                        "tool_output": "AssertionError: expected clock_skew=10",
                        "status": "error",
                    },
                    {
                        "kind": "tool_call",
                        "tool_name": "edit_file",
                        "tool_args": {
                            "path": "src/auth/jwt.py",
                            "target": "leeway=5",
                            "replacement": "leeway=10",
                        },
                        "tool_output": "Updated jwt.py",
                    },
                    {
                        "kind": "tool_call",
                        "tool_name": "run_pytest",
                        "tool_args": {"target": "tests/test_jwt.py"},
                        "tool_output": "3 passed in 0.14s",
                        "status": "ok",
                    },
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
    ),
    DemoSample(
        key="hybrid_zh",
        title="Hybrid ZH — gRPC 超时修复",
        preset="hybrid",
        format="json",
        payload=json.dumps(
            {
                "metadata": {"source": "builtin_demo", "language": "zh"},
                "steps": [
                    {
                        "kind": "thought",
                        "text": "用户反馈支付网关的 gRPC 客户端经常抛出 DEADLINE_EXCEEDED 异常。",
                    },
                    {
                        "kind": "tool_call",
                        "tool_name": "search_files",
                        "tool_args": {"pattern": "payment_stub", "path": "services/"},
                        "tool_output": "services/pay_client.py:29",
                    },
                    {
                        "kind": "tool_call",
                        "tool_name": "read_file",
                        "tool_args": {"path": "services/pay_client.py"},
                        "tool_output": "timeout=0.05  # 50ms hardcoded",
                    },
                    {
                        "kind": "thought",
                        "text": "原来如此：超时时间被硬编码为50毫秒，而在高峰期TLS握手就会超过该阈值！",
                    },
                    {
                        "kind": "tool_call",
                        "tool_name": "patch",
                        "tool_args": {
                            "path": "services/pay_client.py",
                            "old_string": "timeout=0.05",
                        },
                        "tool_output": "YAML config key missing",
                        "status": "error",
                    },
                    {
                        "kind": "tool_call",
                        "tool_name": "patch",
                        "tool_args": {
                            "path": "services/pay_client.py",
                            "old_string": "timeout=0.05",
                            "new_string": "timeout=settings.GRPC_TIMEOUT_SEC",
                        },
                        "tool_output": "已修改 services/pay_client.py",
                    },
                    {
                        "kind": "tool_call",
                        "tool_name": "run_pytest",
                        "tool_args": {"target": "tests/test_pay_client.py"},
                        "tool_output": "6 passed in 0.15s",
                        "status": "ok",
                    },
                    {
                        "kind": "thought",
                        "text": "结论：已将硬编码的50ms超时改为可配置参数 GRPC_TIMEOUT_SEC，测试全部通过。",
                    },
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
    ),
    DemoSample(
        key="hybrid_ru",
        title="Hybrid RU — Скидка (Decimal)",
        preset="hybrid",
        format="json",
        payload=json.dumps(
            {
                "metadata": {"source": "builtin_demo", "language": "ru"},
                "steps": [
                    {
                        "kind": "thought",
                        "text": "Нужно исправить округление скидки в модуле расчёта счетов.",
                    },
                    {
                        "kind": "tool_call",
                        "tool_name": "search_files",
                        "tool_args": {"pattern": "apply_discount", "path": "billing/"},
                        "tool_output": "billing/calc.py:34",
                    },
                    {
                        "kind": "tool_call",
                        "tool_name": "read_file",
                        "tool_args": {"path": "billing/calc.py"},
                        "tool_output": "total = round(price * 0.85, 2)",
                    },
                    {
                        "kind": "thought",
                        "text": "Ага, float round даёт погрешность в копейках; переходим на Decimal с ROUND_HALF_UP!",
                    },
                    {
                        "kind": "tool_call",
                        "tool_name": "edit_file",
                        "tool_args": {
                            "path": "billing/calc.py",
                            "target": "round(price * 0.85, 2)",
                        },
                        "tool_output": "SyntaxError: missing paren",
                        "status": "error",
                    },
                    {
                        "kind": "tool_call",
                        "tool_name": "edit_file",
                        "tool_args": {
                            "path": "billing/calc.py",
                            "target": "Decimal(price) * Decimal('0.85')",
                        },
                        "tool_output": "Updated billing/calc.py",
                    },
                    {
                        "kind": "tool_call",
                        "tool_name": "run_pytest",
                        "tool_args": {"target": "tests/test_billing.py"},
                        "tool_output": "7 passed in 0.12s",
                        "status": "ok",
                    },
                    {
                        "kind": "thought",
                        "text": "Итог: расчёт скидки переведён на Decimal ROUND_HALF_UP и проверен тестами.",
                    },
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
    ),
)


def _dict_to_trace_step(raw: dict[str, Any]) -> TraceStep:
    kwargs: dict[str, Any] = {}
    extra: dict[str, Any] = {}
    for key, val in raw.items():
        if key in _TRACE_STEP_FIELDS:
            kwargs[key] = val
        else:
            extra[key] = val
    if extra:
        base_meta = kwargs.get("metadata")
        merged = dict(base_meta) if isinstance(base_meta, dict) else {}
        merged.update(extra)
        kwargs["metadata"] = merged
    if "text" not in kwargs or kwargs["text"] is None:
        kwargs["text"] = ""
    return TraceStep(**kwargs)


def _steps_from_sequence(items: list[Any]) -> TraceDocument:
    steps: list[TraceStep] = []
    for item in items:
        if isinstance(item, str):
            cleaned = item.strip()
            if cleaned:
                steps.append(TraceStep(text=cleaned))
        elif isinstance(item, dict):
            steps.append(_dict_to_trace_step(item))
        else:
            raise ValueError(
                f"Each step in list must be a string or object, got {type(item).__name__}"
            )
    if not steps:
        raise ValueError("Trace contains zero non-empty steps")
    return TraceDocument(steps=steps)


def _parse_json_object(obj: Any, trace_index: int = 0) -> tuple[TraceDocument, str, list[dict[str, Any]] | None]:
    if isinstance(obj, list):
        if not obj:
            raise ValueError("JSON list is empty")
        if all(isinstance(x, str) for x in obj):
            return _steps_from_sequence(obj), "json_list", None
        if all(isinstance(x, dict) for x in obj):
            # Could be either list[TraceStep dict] or list[TraceDocument dict]
            if "steps" in obj[0] and isinstance(obj[0]["steps"], list):
                idx = max(0, min(int(trace_index), len(obj) - 1))
                meta_list = [
                    {
                        "index": i,
                        "id": str(rec.get("id", f"trace_{i}")),
                        "num_steps": len(rec.get("steps", [])),
                        "mode": rec.get("mode"),
                        "language": rec.get("language"),
                    }
                    for i, rec in enumerate(obj)
                    if isinstance(rec, dict) and isinstance(rec.get("steps"), list)
                ]
                chosen = obj[idx]
                doc = _steps_from_sequence(chosen["steps"])
                doc_meta = chosen.get("metadata")
                if isinstance(doc_meta, dict):
                    doc.metadata = doc_meta
                return doc, "json_collection", meta_list
            return _steps_from_sequence(obj), "json_steps", None
        raise ValueError("JSON array elements must be strings or objects")

    if isinstance(obj, dict):
        raw_steps = obj.get("steps")
        if not isinstance(raw_steps, list):
            raise ValueError(
                "JSON object must contain a 'steps' list (e.g. {\"steps\": [...]})"
            )
        doc = _steps_from_sequence(raw_steps)
        if isinstance(obj.get("metadata"), dict):
            doc.metadata = obj["metadata"]
        return doc, "json_document", None

    raise ValueError(
        f"Expected JSON array or object with 'steps', got {type(obj).__name__}"
    )


def _parse_jsonl_text(
    text: str,
    trace_index: int = 0,
) -> tuple[TraceDocument, str, list[dict[str, Any]] | None]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("JSONL input is empty")
    parsed: list[Any] = []
    for line_no, line in enumerate(lines, start=1):
        try:
            parsed.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL on line {line_no}: {exc.msg}") from exc

    if all(isinstance(item, dict) and isinstance(item.get("steps"), list) for item in parsed):
        idx = max(0, min(int(trace_index), len(parsed) - 1))
        meta_list = [
            {
                "index": i,
                "id": str(rec.get("id", f"trace_{i}")),
                "num_steps": len(rec.get("steps", [])),
                "mode": rec.get("mode"),
                "language": rec.get("language"),
            }
            for i, rec in enumerate(parsed)
        ]
        chosen = parsed[idx]
        doc = _steps_from_sequence(chosen["steps"])
        if isinstance(chosen.get("metadata"), dict):
            doc.metadata = chosen["metadata"]
        return doc, "jsonl_document", meta_list

    return _steps_from_sequence(parsed), "jsonl_steps", None


def parse_trace_collection(
    payload: Any,
    input_format: str = "auto",
    trace_index: int = 0,
) -> tuple[TraceDocument, str, list[dict[str, Any]] | None]:
    """Parse raw text, JSON, or JSONL payloads into a TraceDocument + detected format."""
    if not isinstance(input_format, str):
        raise ValueError("input_format must be a string")
    fmt = input_format.strip().lower()
    if fmt not in ("auto", "text", "json", "jsonl"):
        raise ValueError(f"Unsupported input_format: {input_format!r}")

    if isinstance(payload, (list, dict)):
        if fmt == "text":
            raise ValueError("Plain text mode requires a string payload")
        return _parse_json_object(payload, trace_index=trace_index)

    if not isinstance(payload, str):
        raise ValueError(f"Trace payload must be str, list, or dict; got {type(payload).__name__}")

    stripped = payload.strip()
    if not stripped:
        raise ValueError("Trace input is empty")

    if fmt == "text":
        doc = TraceDocument.from_text(stripped)
        if len(doc) == 0:
            raise ValueError("Trace input produced zero steps")
        return doc, "text", None

    if fmt == "json":
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON: {exc.msg}") from exc
        return _parse_json_object(obj, trace_index=trace_index)

    if fmt == "jsonl":
        return _parse_jsonl_text(stripped, trace_index=trace_index)

    # fmt == "auto"
    if stripped[0] in ("[", "{"):
        try:
            obj = json.loads(stripped)
            return _parse_json_object(obj, trace_index=trace_index)
        except json.JSONDecodeError:
            # Might be JSONL where lines each start with '{'
            lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
            if len(lines) > 1 and all(ln.startswith("{") for ln in lines):
                return _parse_jsonl_text(stripped, trace_index=trace_index)
            if lines[0].startswith("{") or lines[0].startswith("["):
                try:
                    json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON/JSONL syntax: {exc.msg}") from exc

    doc = TraceDocument.from_text(stripped)
    if len(doc) == 0:
        raise ValueError("Trace input produced zero steps")
    return doc, "text", None


def parse_trace_payload(
    payload: Any,
    input_format: str = "auto",
) -> tuple[TraceDocument, str]:
    """Parse raw text, JSON, or JSONL payload into ``(TraceDocument, detected_format)``."""
    doc, detected, _ = parse_trace_collection(payload, input_format=input_format, trace_index=0)
    return doc, detected


def _resolve_config_path(config_path: str | Path | None) -> Path:
    if config_path is not None:
        return Path(config_path)
    cwd_cfg = Path("config.yaml")
    if cwd_cfg.is_file():
        return cwd_cfg
    repo_cfg = Path(__file__).resolve().parents[1] / "config.yaml"
    if repo_cfg.is_file():
        return repo_cfg
    raise FileNotFoundError(
        "Could not locate config.yaml in current directory or repository root; pass --config"
    )


class DemoApp:
    """Thread-safe stateful wrapper caching TraceCompressor instances by preset."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        *,
        models_dir: str | Path | None = None,
        local_files_only: bool | None = None,
    ) -> None:
        self.config_path = _resolve_config_path(config_path)
        self.models_dir = str(models_dir) if models_dir is not None else None
        self.local_files_only = local_files_only
        raw = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {}
        self._config_dict: dict[str, Any] = raw
        self._presets_meta: dict[str, dict[str, Any]] = self._extract_presets_meta(raw)
        self._cache: dict[str, TraceCompressor] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _extract_presets_meta(raw: dict[str, Any]) -> dict[str, dict[str, Any]]:
        presets_raw = raw.get("presets") or {}
        meta: dict[str, dict[str, Any]] = {}
        for name, body in presets_raw.items():
            pipe = body.get("pipeline") or {}
            scorers_cfg = [
                sc for sc in (body.get("scorers") or []) if sc.get("enabled", True)
            ]
            weights = {sc["name"]: float(sc.get("weight", 1.0)) for sc in scorers_cfg}
            model_name = "custom"
            for sc in scorers_cfg:
                params = sc.get("params") or {}
                if "model_name" in params:
                    model_name = str(params["model_name"])
                    break
            meta[name] = {
                "pipeline": {
                    "min_score": float(pipe.get("min_score", 0.55)),
                    "peak_distance": int(pipe.get("peak_distance", 2)),
                    "prominence": float(pipe.get("prominence", 0.08))
                    if pipe.get("prominence") is not None
                    else 0.08,
                },
                "weights": weights,
                "scorers": list(weights.keys()),
                "model": model_name,
            }
        return meta

    def get_info(self) -> dict[str, Any]:
        return {
            "config_path": str(self.config_path),
            "default_preset": self._config_dict.get("default_preset", "fast"),
            "offline": bool(self.local_files_only),
            "models_dir": self.models_dir,
            "presets": self._presets_meta,
            "samples": [
                {
                    "key": s.key,
                    "title": s.title,
                    "preset": s.preset,
                    "format": s.format,
                    "payload": s.payload,
                }
                for s in _BUILTIN_SAMPLES
            ],
        }

    def _get_compressor(self, preset: str) -> TraceCompressor:
        if preset not in self._presets_meta:
            available = ", ".join(self._presets_meta.keys())
            raise KeyError(f"Unknown preset {preset!r}. Available: {available}")
        with self._lock:
            if preset not in self._cache:
                self._cache[preset] = TraceCompressor.from_dict(
                    self._config_dict,
                    preset=preset,
                    models_dir=self.models_dir,
                    local_files_only=self.local_files_only,
                )
            return self._cache[preset]

    def _with_overrides(
        self,
        base: TraceCompressor,
        overrides: dict[str, Any] | None,
    ) -> TraceCompressor:
        if not overrides:
            return base

        pipe = base.pipeline
        min_score = (
            float(overrides["min_score"])
            if overrides.get("min_score") is not None
            else pipe.min_score
        )
        peak_distance = (
            int(overrides["peak_distance"])
            if overrides.get("peak_distance") is not None
            else pipe.peak_distance
        )
        prominence = (
            float(overrides["prominence"])
            if overrides.get("prominence") is not None
            else pipe.prominence
        )

        raw_weights = overrides.get("weights")
        scorers: list[tuple[Any, float]] = []
        if isinstance(raw_weights, dict):
            for name, (scorer_obj, default_w) in base._scorers.items():
                w = float(raw_weights.get(name, default_w))
                if w < 0.0:
                    raise ValueError(f"Weight for {name!r} must be >= 0, got {w}")
                scorers.append((scorer_obj, w))
            if sum(w for _, w in scorers) <= 1e-12:
                raise ValueError("At least one scorer weight must be > 0")
        else:
            scorers = base.scorers

        return TraceCompressor(
            scorers=scorers,
            peak_distance=peak_distance,
            min_score=min_score,
            prominence=prominence,
            normalization=pipe.normalization,
            include_edges=pipe.include_edges,
            kind_aware_weights=pipe.kind_aware_weights,
            dedup_similarity_threshold=pipe.dedup_similarity_threshold,
            tool_dedup_similarity_threshold=pipe.tool_dedup_similarity_threshold,
            tool_dedup_min_arg_jaccard=pipe.tool_dedup_min_arg_jaccard,
            protect_distinct_tool_targets=pipe.protect_distinct_tool_targets,
            modality_aware_peaks=pipe.modality_aware_peaks,
            error_step_penalty=pipe.error_step_penalty,
            min_peaks=pipe.min_peaks,
            min_peak_score_floor=pipe.min_peak_score_floor,
            max_peaks=pipe.max_peaks,
            min_ratio=pipe.min_ratio,
            max_ratio=pipe.max_ratio,
            splitter=base.splitter,
        )

    def compress_request(self, body: dict[str, Any]) -> dict[str, Any]:
        preset = str(body.get("preset") or self._config_dict.get("default_preset", "fast"))
        input_format = str(body.get("format") or "auto")
        trace_index = int(body.get("trace_index") or 0)
        payload = body.get("payload")
        overrides = body.get("overrides")
        if overrides is not None and not isinstance(overrides, dict):
            raise ValueError("overrides must be a JSON object")

        doc, detected_format, available_traces = parse_trace_collection(
            payload,
            input_format=input_format,
            trace_index=trace_index,
        )
        base_comp = self._get_compressor(preset)
        active_comp = self._with_overrides(base_comp, overrides)

        t0 = time.perf_counter()
        result = active_comp.compress(doc)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        preset_meta = self._presets_meta[preset]
        active_weights = {
            name: float(w) for name, (_, w) in active_comp._scorers.items()
        }
        steps_payload = [
            {
                "index": i,
                "kind": step.kind,
                "text": step.text,
                "semantic_text": step.as_semantic_text(),
                "id": step.id,
                "metadata": step.metadata,
                "tool_name": step.tool_name,
                "tool_args": step.tool_args,
                "tool_output": step.tool_output,
                "status": step.status,
            }
            for i, step in enumerate(doc.steps)
        ]

        return {
            "meta": {
                "preset": preset,
                "model": preset_meta["model"],
                "detected_format": detected_format,
                "latency_ms": latency_ms,
                "pipeline": {
                    "min_score": float(active_comp.pipeline.min_score),
                    "peak_distance": int(active_comp.pipeline.peak_distance),
                    "prominence": float(active_comp.pipeline.prominence or 0.0),
                },
                "weights": active_weights,
                "available_traces": available_traces,
                "trace_index": trace_index,
            },
            "steps": steps_payload,
            "result": result.to_dict(),
            "markdown": result.to_markdown(include_breakdown=True),
            "json": result.to_json(indent=2),
        }


def _make_handler(app: DemoApp) -> type[BaseHTTPRequestHandler]:
    class DemoHandler(BaseHTTPRequestHandler):
        def _send_bytes(
            self, status: int, content_type: str, body: bytes
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, data: Any) -> None:
            encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", encoded)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                html = _UI_PATH.read_bytes()
                self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html)
                return
            if path == "/api/info":
                self._send_json(HTTPStatus.OK, app.get_info())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path != "/api/compress":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                return
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("Request body must be a JSON object")
                response = app.compress_request(body)
                self._send_json(HTTPStatus.OK, response)
            except (ValueError, KeyError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            except Exception as exc:  # pragma: no cover
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Compression failed: {exc}"},
                )

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return DemoHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    config_path: str | Path | None = None,
    *,
    models_dir: str | Path | None = None,
    local_files_only: bool | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ``ThreadingHTTPServer`` serving the Bonsai interactive web demo."""
    app = DemoApp(
        config_path=config_path,
        models_dir=models_dir,
        local_files_only=local_files_only,
    )
    return ThreadingHTTPServer((host, port), _make_handler(app))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m demo",
        description="Launch the local Bonsai interactive web demo (no external dependencies).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--models-dir", default=None, help="Local models directory for offline use")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force local_files_only=True (air-gapped mode)",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not open the browser automatically",
    )
    args = parser.parse_args(argv)

    server = create_server(
        host=args.host,
        port=args.port,
        config_path=args.config,
        models_dir=args.models_dir,
        local_files_only=True if args.offline else None,
    )
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}"
    print(f"Bonsai Demo running at {url}")
    print("Supported upload/paste formats: plain text (.txt/.md), JSON, JSONL")
    print("Press Ctrl+C to stop.")

    if not args.no_open:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Bonsai Demo.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
