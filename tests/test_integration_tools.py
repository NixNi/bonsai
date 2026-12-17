"""Integration tests for pure tool-use and hybrid agent traces."""

from __future__ import annotations

import json
from pathlib import Path

from trace_compressor import TraceCompressor, TraceDocument, TraceStep

REPO_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"


def _build_pure_tool_trace() -> TraceDocument:
    """13-step tool trace: search -> dead-end -> discovery -> edit -> error -> fix -> pass."""
    steps = [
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
    return TraceDocument(steps=steps)


def _build_hybrid_trace() -> TraceDocument:
    """12-step hybrid trace mixing thoughts and tool invocations."""
    steps = [
        TraceStep(
            kind="thought",
            text=(
                "Users report intermittent 502 errors on the webhook endpoint; "
                "could it be a worker timeout or an unhandled payload format?"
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
            text="Wait, is retry_timeout=2 too short or is parse_webhook_signature crashing...?",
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
            text="Root cause confirmed: missing case-insensitive header lookup in receiver.py.",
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
            text=(
                "Decision: deploy the case-insensitive header fix and monitor 502 rate "
                "for 24 hours."
            ),
            id="h9",
        ),
    ]
    return TraceDocument(steps=steps)


def test_integration_pure_tool_trace_with_tools_only_preset() -> None:
    compressor = TraceCompressor.from_config(REPO_CONFIG, preset="tools_only")
    doc = _build_pure_tool_trace()
    result = compressor.compress(doc)

    assert result.total_steps == 13
    assert 0 < len(result.decision_points) < result.total_steps
    assert 0.0 < result.compression_ratio < 0.65

    selected_indices = {dp.step_index for dp in result.decision_points}
    # Dead-end billing grep (step 2) should NOT be selected
    assert 2 not in selected_indices
    # Key inflection points (e.g. discovery/edit/pivot/verify) should be captured
    assert any(idx in selected_indices for idx in (3, 6, 8, 9, 10))

    md = result.to_markdown(include_breakdown=True)
    assert "## Score Breakdown" in md
    payload = json.loads(result.to_json())
    assert payload["total_steps"] == 13
    assert all(dp["kind"] == "tool_call" for dp in payload["decision_points"])


def test_integration_hybrid_trace_with_hybrid_preset() -> None:
    compressor = TraceCompressor.from_config(REPO_CONFIG, preset="hybrid")
    doc = _build_hybrid_trace()
    result = compressor.compress(doc)

    assert result.total_steps == 10
    assert 0 < len(result.decision_points) < result.total_steps
    assert 0.0 < result.compression_ratio < 0.65

    selected_indices = {dp.step_index for dp in result.decision_points}
    # Should capture key pivots/decisions across thoughts & tools (e.g., h5/h6/h9)
    assert any(idx in selected_indices for idx in (5, 6, 7, 9))

    md = result.to_markdown(include_breakdown=True)
    assert "## Score Breakdown" in md
    payload = json.loads(result.to_json())
    assert payload["total_steps"] == 10
