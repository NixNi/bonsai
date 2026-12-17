"""Unit and HTTP integration tests for the Bonsai interactive web demo."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import pytest

from demo.server import DemoApp, create_server, parse_trace_payload

REPO_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"


def test_parse_trace_payload_variants_and_errors() -> None:
    # 1. Raw plain text (RU & ZH)
    doc_ru, fmt_ru = parse_trace_payload("Первый шаг.\nВторой шаг: решение.")
    assert fmt_ru == "text"
    assert len(doc_ru) == 2

    doc_zh, fmt_zh = parse_trace_payload("数据库延迟升高。最终方案：关闭同步触发器。")
    assert fmt_zh == "text"
    assert len(doc_zh) == 2

    # 2. JSON list of strings
    doc_list, fmt_list = parse_trace_payload('["Alpha step.", "Beta conclusion."]')
    assert fmt_list == "json_list"
    assert doc_list.texts == ["Alpha step.", "Beta conclusion."]

    # 3. JSON list of TraceStep dicts
    steps_json = json.dumps(
        [
            {"kind": "thought", "text": "Inspect auth module."},
            {
                "kind": "tool_call",
                "tool_name": "grep_code",
                "tool_args": {"q": "jwt"},
                "tool_output": "src/auth.py:10",
                "status": "ok",
                "custom_field": "extra_kept_in_meta",
            },
        ]
    )
    doc_steps, fmt_steps = parse_trace_payload(steps_json, input_format="json")
    assert fmt_steps == "json_steps"
    assert len(doc_steps) == 2
    assert doc_steps.steps[1].tool_name == "grep_code"
    assert doc_steps.steps[1].metadata == {"custom_field": "extra_kept_in_meta"}

    # 4. JSON document object
    doc_obj, fmt_obj = parse_trace_payload(
        json.dumps({"metadata": {"env": "prod"}, "steps": ["A.", "B."]})
    )
    assert fmt_obj == "json_document"
    assert doc_obj.metadata == {"env": "prod"}
    assert len(doc_obj) == 2

    # 5. JSONL step lines
    jsonl_steps = (
        '{"kind": "thought", "text": "Start"}\n'
        '{"kind": "tool_call", "tool_name": "read_file", "tool_args": {"path": "a.py"}}\n'
    )
    doc_jsonl, fmt_jsonl = parse_trace_payload(jsonl_steps, input_format="auto")
    assert fmt_jsonl == "jsonl_steps"
    assert len(doc_jsonl) == 2
    assert doc_jsonl.steps[1].tool_name == "read_file"

    # 6. Invalid inputs raise ValueError
    with pytest.raises(ValueError):
        parse_trace_payload("   ")
    with pytest.raises(ValueError):
        parse_trace_payload("{bad json", input_format="json")
    with pytest.raises(ValueError):
        parse_trace_payload('{"no_steps": true}', input_format="json")
    with pytest.raises(ValueError):
        parse_trace_payload("not json", input_format="jsonl")


_DIRECT_OPENER = build_opener(ProxyHandler({}))


def _http_json(
    url: str,
    *,
    method: str = "GET",
    body: dict | None = None,
) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with _DIRECT_OPENER.open(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_demo_http_server_endpoints_offline() -> None:
    server = create_server(
        host="127.0.0.1",
        port=0,
        config_path=REPO_CONFIG,
        local_files_only=True,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"

    try:
        # 1. GET / serves the HTML upload UI
        with _DIRECT_OPENER.open(f"{base_url}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
        assert "Bonsai" in html
        assert 'id="file-input"' in html

        # 2. GET /api/info returns presets and builtin samples
        status, info = _http_json(f"{base_url}/api/info")
        assert status == 200
        assert {"fast", "tools_only", "hybrid"} <= set(info["presets"].keys())
        assert len(info["samples"]) >= 4

        # 3. POST /api/compress on Chinese raw text (`fast` preset, local cache)
        status, res_zh = _http_json(
            f"{base_url}/api/compress",
            method="POST",
            body={
                "preset": "fast",
                "format": "auto",
                "payload": "\n".join(
                    [
                        "线上秒杀活动开始后，商品详情接口出现大面积超时。",
                        "让我想想。",
                        "监控显示同一秒大量热点Key过期打垮了MySQL连接池！",
                        "结论：采用随机TTL抖动加逻辑过期保护MySQL。",
                    ]
                ),
            },
        )
        assert status == 200
        assert res_zh["meta"]["detected_format"] == "text"
        assert res_zh["result"]["total_steps"] == 4
        assert len(res_zh["result"]["decision_points"]) >= 1
        assert "## Score Breakdown" in res_zh["markdown"]

        # 4. POST /api/compress on tools_only JSON steps
        tools_sample = next(s for s in info["samples"] if s["key"] == "tools_jwt")
        status, res_tools = _http_json(
            f"{base_url}/api/compress",
            method="POST",
            body={
                "preset": "tools_only",
                "format": "json",
                "payload": tools_sample["payload"],
            },
        )
        assert status == 200
        assert res_tools["meta"]["detected_format"] == "json_document"
        assert len(res_tools["result"]["decision_points"]) >= 1
        assert "phase_transition" in res_tools["result"]["breakdown"]

        # 5. POST /api/compress on hybrid with live overrides
        hybrid_sample = next(s for s in info["samples"] if s["key"] == "hybrid_zh")
        status, res_hyb = _http_json(
            f"{base_url}/api/compress",
            method="POST",
            body={
                "preset": "hybrid",
                "format": "json",
                "payload": hybrid_sample["payload"],
                "overrides": {
                    "min_score": 0.45,
                    "peak_distance": 1,
                    "prominence": 0.02,
                    "weights": {"semantic_boundary": 0.30, "phase_transition": 0.20},
                },
            },
        )
        assert status == 200
        assert res_hyb["meta"]["pipeline"]["min_score"] == pytest.approx(0.45)
        assert res_hyb["meta"]["pipeline"]["peak_distance"] == 1
        assert res_hyb["meta"]["weights"]["semantic_boundary"] == pytest.approx(0.30)

        # 6. Error handling returns 400 JSON
        status_err, err_json = _http_json(
            f"{base_url}/api/compress",
            method="POST",
            body={"preset": "fast", "format": "json", "payload": "{broken"},
        )
        assert status_err == 400
        assert "error" in err_json

        status_unk, unk_json = _http_json(
            f"{base_url}/api/compress",
            method="POST",
            body={"preset": "does_not_exist", "format": "text", "payload": "One step."},
        )
        assert status_unk == 400
        assert "Unknown preset" in unk_json["error"]
    finally:
        server.shutdown()
        server.server_close()


def test_demo_app_jsonl_collection_trace_index() -> None:
    app = DemoApp(config_path=REPO_CONFIG, local_files_only=True)
    jsonl_multi = "\n".join(
        [
            json.dumps({"id": "tr_1", "steps": ["First trace step A.", "First trace step B."]}),
            json.dumps({"id": "tr_2", "steps": ["Second trace step X.", "Second trace step Y.", "Second trace step Z."]}),
        ]
    )
    out = app.compress_request(
        {"preset": "fast", "format": "jsonl", "payload": jsonl_multi, "trace_index": 1}
    )
    assert out["meta"]["detected_format"] == "jsonl_document"
    assert len(out["meta"]["available_traces"]) == 2
    assert out["result"]["total_steps"] == 3
    assert out["steps"][0]["text"] == "Second trace step X."
