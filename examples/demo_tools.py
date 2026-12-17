"""Demonstration of Phase 2 pure tool-use and hybrid agent trace compression."""

from __future__ import annotations

from pathlib import Path

from trace_compressor import TraceCompressor, TraceDocument, TraceStep

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"

PURE_TOOL_STEPS = [
    TraceStep(
        kind="tool_call",
        tool_name="list_files",
        tool_args={"dir": "src/"},
        tool_output="src/api/ src/auth/ src/db/",
        status="ok",
        id="t0",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="grep_code",
        tool_args={"query": "old_session_flag", "path": "src/api/"},
        tool_output="No matches found",
        status="ok",
        id="t1",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="grep_code",
        tool_args={"query": "verify_jwt", "path": "src/auth/"},
        tool_output="src/auth/tokens.py:55 def verify_jwt(token)",
        status="ok",
        id="t2",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="read_file",
        tool_args={"path": "src/auth/tokens.py"},
        tool_output="jwt_decode_strict_clock",
        status="ok",
        id="t3",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="edit_file",
        tool_args={"path": "src/auth/tokens.py", "target": "jwt_decode_strict_clock"},
        tool_output="Patched src/auth/tokens.py (leeway=30)",
        status="ok",
        id="t4",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="run_pytest",
        tool_args={"target": "tests/test_tokens.py"},
        tool_output="FAILED test_expired_jwt_rejected",
        status="error",
        id="t5",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="edit_file",
        tool_args={
            "path": "src/auth/tokens.py",
            "target": "jwt_decode_strict_clock",
            "leeway": 5,
        },
        tool_output="Patched src/auth/tokens.py (leeway=5)",
        status="ok",
        id="t6",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="run_pytest",
        tool_args={"target": "tests/test_tokens.py"},
        tool_output="4 passed in 0.14s",
        status="ok",
        id="t7",
    ),
]

HYBRID_STEPS = [
    TraceStep(
        kind="thought",
        text=(
            "Latency spiked after deploy; could the cache layer or DB pool be "
            "the bottleneck?"
        ),
        id="h0",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="grep_code",
        tool_args={"query": "pool_size", "path": "src/db/"},
        tool_output="src/db/engine.py:14 create_pool(max_size=5)",
        status="ok",
        id="h1",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="read_file",
        tool_args={"path": "src/db/engine.py"},
        tool_output="create_pool max_size=5 pool_timeout=1",
        status="ok",
        id="h2",
    ),
    TraceStep(
        kind="thought",
        text="Aha: max_size=5 is far below our 40 concurrent workers!",
        id="h3",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="edit_file",
        tool_args={"path": "src/db/engine.py", "target": "create_pool", "max_size": 32},
        tool_output="Updated src/db/engine.py",
        status="ok",
        id="h4",
    ),
    TraceStep(
        kind="tool_call",
        tool_name="run_pytest",
        tool_args={"target": "tests/test_db_pool.py"},
        tool_output="6 passed in 0.21s",
        status="ok",
        id="h5",
    ),
    TraceStep(
        kind="thought",
        text="Decision: keep max_size=32 in engine.py and monitor pool wait time.",
        id="h6",
    ),
]


def main() -> None:
    print("=== 1. Pure tool-use trace (preset='tools_only') ===")
    tools_compressor = TraceCompressor.from_config(CONFIG_PATH, preset="tools_only")
    tools_res = tools_compressor.compress(TraceDocument(steps=PURE_TOOL_STEPS))
    print(tools_res.to_markdown(include_scores=True, include_breakdown=True))

    print("=== 2. Hybrid trace (preset='hybrid') ===")
    hybrid_compressor = TraceCompressor.from_config(CONFIG_PATH, preset="hybrid")
    hybrid_res = hybrid_compressor.compress(TraceDocument(steps=HYBRID_STEPS))
    print(hybrid_res.to_markdown(include_scores=True, include_breakdown=True))


if __name__ == "__main__":
    main()
