"""Unit tests for Phase 2 tool-use contracts, new scorers, and adapted text scorers."""

from __future__ import annotations

import numpy as np
import pytest

from trace_compressor import (
    DataFlowScorer,
    GraphCentralityScorer,
    LoopAndPivotScorer,
    NLIDecisionScorer,
    OutputNoveltyScorer,
    PhaseTransitionScorer,
    SemanticBoundaryScorer,
    StructuralShiftScorer,
    TraceCompressor,
    TraceContext,
    TraceDocument,
    TraceStep,
)

from .conftest import MockEmbedder, MockNLIPredictor


def test_trace_step_tool_fields_and_semantic_text() -> None:
    thought = TraceStep(text="Thinking through options.")
    assert thought.kind == "thought"
    assert thought.as_semantic_text() == "Thinking through options."

    tool_step = TraceStep(
        kind="tool_call",
        tool_name="read_file",
        tool_args={"path": "src/auth/jwt.py", "limit": 50},
        tool_output="def verify_token(): ...",
        status="ok",
    )
    assert tool_step.text == ""
    sem_text = tool_step.as_semantic_text()
    assert "read_file" in sem_text
    assert "path=src/auth/jwt.py" in sem_text
    assert "limit=50" in sem_text

    err_result = TraceStep(
        kind="tool_result",
        tool_name="run_tests",
        tool_output="AssertionError in test_login",
        status="error",
    )
    err_sem = err_result.as_semantic_text()
    assert "run_tests" in err_sem
    assert "[error]" in err_sem
    assert "AssertionError" in err_sem

    # Empty-text tool steps must NOT be dropped by TraceDocument.from_steps
    doc = TraceDocument.from_steps([thought, tool_step, "   ", err_result])
    assert len(doc) == 3
    assert doc.semantic_texts[1] == sem_text


def test_trace_step_validation_for_kind_and_status() -> None:
    with pytest.raises(ValueError):
        TraceStep(kind="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TraceStep(kind="tool_call", tool_name="ls", status="pending")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TraceStep(kind="tool_call", tool_args=["not_a_dict"])  # type: ignore[arg-type]


def test_phase_transition_scorer() -> None:
    steps = [
        TraceStep(kind="thought", text="Let's start exploring."),
        TraceStep(kind="tool_call", tool_name="list_files"),
        TraceStep(kind="tool_call", tool_name="grep_code"),
        TraceStep(kind="tool_call", tool_name="read_file"),
        TraceStep(kind="tool_call", tool_name="edit_file"),
        TraceStep(kind="tool_call", tool_name="write_file"),
        TraceStep(kind="tool_call", tool_name="run_pytest"),
        TraceStep(kind="tool_call", tool_name="custom_widget"),
    ]
    ctx = TraceContext(TraceDocument.from_steps(steps))
    scorer = PhaseTransitionScorer(phase_mapping={"custom_widget": "verify"})
    scores = scorer.score(ctx)

    assert scores[0] == 0.0  # thought step -> 0
    assert scores[1] == pytest.approx(0.4)  # first tool step
    assert scores[2] == 0.0  # explore -> explore
    assert scores[3] == 0.0  # explore -> explore
    assert scores[4] == pytest.approx(1.0)  # explore -> mutate
    assert scores[5] == 0.0  # mutate -> mutate
    assert scores[6] == pytest.approx(0.9)  # mutate -> verify
    assert scores[7] == 0.0  # custom_widget mapped to verify -> no transition


def test_data_flow_scorer_links_outputs_to_downstream_args() -> None:
    steps = [
        TraceStep(
            kind="tool_call",
            tool_name="grep_code",
            tool_args={"query": "missing_symbol"},
            tool_output="No matches found in legacy/unused.py",
        ),
        TraceStep(
            kind="tool_call",
            tool_name="grep_code",
            tool_args={"query": "verify_token"},
            tool_output="src/auth/jwt.py:42 def verify_token(token)",
        ),
        TraceStep(
            kind="tool_call",
            tool_name="read_file",
            tool_args={"path": "src/auth/jwt.py"},
            tool_output="token_expiry_check_v2",
        ),
        TraceStep(
            kind="tool_call",
            tool_name="edit_file",
            tool_args={"path": "src/auth/jwt.py", "target": "token_expiry_check_v2"},
            tool_output="updated",
        ),
    ]
    ctx = TraceContext(TraceDocument.from_steps(steps))
    scorer = DataFlowScorer()
    scores = scorer.score(ctx)

    assert scores[0] == 0.0  # dead-end output
    assert scores[1] > 0.0  # jwt.py used in steps 2 and 3
    assert scores[2] > 0.0  # token_expiry_check_v2 used in step 3
    assert scores[3] == 0.0  # last step has no downstream consumers
    assert scores[1] > scores[0]


def test_loop_and_pivot_scorer_collapses_loops_and_flags_pivots() -> None:
    steps = [
        TraceStep(kind="tool_call", tool_name="grep", tool_args={"q": "foo"}),
        TraceStep(kind="tool_call", tool_name="grep", tool_args={"q": "bar"}),
        TraceStep(kind="tool_call", tool_name="grep", tool_args={"q": "baz"}),
        TraceStep(
            kind="tool_call",
            tool_name="run_pytest",
            tool_args={"target": "tests/test_auth.py"},
            status="error",
        ),
        TraceStep(
            kind="tool_call",
            tool_name="edit_file",
            tool_args={"path": "src/auth.py"},
            status="ok",
        ),
        TraceStep(
            kind="tool_call",
            tool_name="edit_file",
            tool_args={"path": "src/auth.py"},
            status="error",
        ),
        TraceStep(
            kind="tool_call",
            tool_name="edit_file",
            tool_args={"path": "src/other.py", "mode": "full_rewrite"},
            status="ok",
        ),
    ]
    ctx = TraceContext(TraceDocument.from_steps(steps))
    scorer = LoopAndPivotScorer()
    scores = scorer.score(ctx)

    # Loop steps 0 & 1 suppressed; loop exit step 2 elevated
    assert scores[0] == 0.0
    assert scores[1] == 0.0
    assert scores[2] == pytest.approx(0.75)

    # Error at step 3 -> tool switch at step 4 gets full pivot_weight (1.0)
    assert scores[3] == 0.0
    assert scores[4] == pytest.approx(1.0)

    # Error at step 5 -> substantial arg change with same tool at step 6 gets pivot score
    assert scores[6] > 0.7


def test_adapted_text_scorers_on_tool_and_hybrid_traces(
    mock_embedder: MockEmbedder,
    mock_nli_predictor: MockNLIPredictor,
) -> None:
    hybrid_steps = [
        TraceStep(
            kind="tool_call",
            tool_name="search_docs",
            tool_args={"q": "[topic_a] auth"},
        ),
        TraceStep(
            kind="thought",
            text="Wait, maybe we should inspect the database logs instead...?",
        ),
        TraceStep(
            kind="tool_call",
            tool_name="edit_file",
            tool_args={"path": "[topic_b] db.py"},
        ),
        TraceStep(kind="thought", text="[DECISION] Switch to connection pooling."),
    ]
    ctx = TraceContext(TraceDocument.from_steps(hybrid_steps))

    sem = SemanticBoundaryScorer(embedder=mock_embedder)
    graph = GraphCentralityScorer(embedder=mock_embedder)
    struct = StructuralShiftScorer()
    nli = NLIDecisionScorer(predictor=mock_nli_predictor)

    sem_scores = sem.score(ctx)
    graph_scores = graph.score(ctx)
    struct_scores = struct.score(ctx)
    nli_scores = nli.score(ctx)

    assert sem_scores.shape == (4,)
    assert graph_scores.shape == (4,)
    assert mock_embedder.call_count == 1  # shared cache via semantic_texts

    # Tool steps (0 and 2) must get exactly 0.0 from StructuralShift and NLI
    assert struct_scores[0] == 0.0
    assert struct_scores[2] == 0.0
    assert struct_scores[3] > struct_scores[1]

    assert nli_scores[0] == 0.0
    assert nli_scores[2] == 0.0
    assert nli_scores[3] == pytest.approx(0.92)
    assert mock_nli_predictor.call_count == 1

    # Pure tool-only trace must NOT even invoke NLI predictor
    pure_tool_ctx = TraceContext(
        TraceDocument.from_steps([hybrid_steps[0], hybrid_steps[2]])
    )
    mock_nli_predictor.call_count = 0
    assert np.all(nli.score(pure_tool_ctx) == 0.0)
    assert np.all(struct.score(pure_tool_ctx) == 0.0)
    assert mock_nli_predictor.call_count == 0


def test_kind_aware_weights_balances_thoughts_and_tools_in_hybrid() -> None:
    steps = [
        TraceStep(kind="thought", text="Initial uncertainty about the config bug?"),
        TraceStep(kind="tool_call", tool_name="grep_code", tool_args={"q": "cfg"}),
        TraceStep(
            kind="thought",
            text="Root cause confirmed: invalid timeout configuration in yaml.",
        ),
        TraceStep(kind="tool_call", tool_name="edit_file", tool_args={"path": "cfg.py"}),
    ]
    compressor = TraceCompressor(
        scorers=[
            (StructuralShiftScorer(), 0.5),
            (PhaseTransitionScorer(), 0.5),
        ],
        min_score=0.5,
        kind_aware_weights=True,
    )
    res = compressor.compress(TraceDocument(steps=steps))
    # Thought step 2 should normalize over thought-only weight (0.5) and reach 1.0,
    # rather than being capped at 0.50 as it would without kind-aware renormalization.
    assert res.combined_scores[2] == pytest.approx(1.0)
    assert res.combined_scores[3] == pytest.approx(1.0)


def test_phase_transition_browser_and_shell_command_classification() -> None:
    steps = [
        TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "a"}),
        TraceStep(kind="tool_call", tool_name="browser_snapshot", tool_args={}),
        TraceStep(kind="tool_call", tool_name="browser_click", tool_args={"ref": "e1"}),
        TraceStep(kind="tool_call", tool_name="browser_vision", tool_args={"q": "check"}),
        TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "ls -la"}),
        TraceStep(
            kind="tool_call",
            tool_name="terminal",
            tool_args={"command": "mkdir -p build"},
        ),
        TraceStep(
            kind="tool_call",
            tool_name="terminal",
            tool_args={"command": "pytest -q tests/"},
        ),
    ]
    ctx = TraceContext(TraceDocument.from_steps(steps))
    scores = PhaseTransitionScorer(entry_score=0.25).score(ctx)

    assert scores[0] == pytest.approx(0.25)  # entry explore
    assert scores[1] == 0.0  # snapshot is explore -> no transition
    assert scores[2] == pytest.approx(1.0)  # explore -> mutate (click)
    assert scores[3] == pytest.approx(0.9)  # mutate -> verify (vision)
    assert scores[4] == pytest.approx(0.75)  # verify -> explore (terminal ls)
    assert scores[5] == pytest.approx(1.0)  # explore -> mutate (terminal mkdir)
    assert scores[6] == pytest.approx(0.9)  # mutate -> verify (terminal pytest)


def test_loop_and_pivot_suppresses_err_retries_and_rewards_recovery() -> None:
    steps = [
        TraceStep(kind="tool_call", tool_name="edit", tool_args={"line": "10"}, status="error"),
        TraceStep(kind="tool_call", tool_name="edit", tool_args={"line": "10"}, status="error"),
        TraceStep(kind="tool_call", tool_name="edit", tool_args={"line": "10"}, status="ok"),
    ]
    ctx = TraceContext(TraceDocument.from_steps(steps))
    scores = LoopAndPivotScorer().score(ctx)

    assert scores[0] == 0.0
    assert scores[1] == 0.0  # failing retry must NOT get pivot/exit boost
    assert scores[2] >= 0.9  # non-error recovery gets rewarded


def test_structural_shift_damps_leadins_and_short_fillers() -> None:
    steps = [
        "Wait, could this be a slow query or a missing index in Postgres...?",
        "Let me think.",
        "So the formula is:",
        "Use a composite index on user_id and created_at.",
    ]
    ctx = TraceContext(TraceDocument.from_steps(steps))
    scores = StructuralShiftScorer().score(ctx)

    assert scores[3] > scores[1]
    assert scores[3] > scores[2]


def test_phase_transition_damps_passive_and_detects_url_and_shell_redirect_and_terminal() -> None:
    steps = [
        TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://example.com/home"}),
        TraceStep(kind="tool_call", tool_name="browser_click", tool_args={"ref": "btn1"}),
        TraceStep(kind="tool_call", tool_name="browser_snapshot", tool_args={}),
        TraceStep(kind="tool_call", tool_name="scroll_down", tool_args={"pixels": 300}),
        TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://hn.algolia.com/"}),
        TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "pwd"}),
        TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "git show HEAD:a.py > /tmp/old.py && diff /tmp/old.py a.py"}),
        TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "git clone https://github.com/org/repo"}),
        TraceStep(kind="tool_call", tool_name="edit_file", tool_args={"path": "a.py"}),
        TraceStep(kind="tool_call", tool_name="submit", tool_args={}),
    ]
    ctx = TraceContext(TraceDocument.from_steps(steps))
    scorer = PhaseTransitionScorer(
        entry_score=0.25,
        passive_step_weight=0.20,
        url_shift_score=0.55,
        terminal_action_boost=0.65,
    )
    scores = scorer.score(ctx)

    # browser_snapshot & scroll_down are passive (damped) and do NOT steal mutate->explore from step 4
    assert scores[2] < 0.25
    assert scores[3] < 0.25
    # step 4 is both mutate->explore (0.65) AND cross-domain url shift (>= 0.55)
    assert scores[4] >= 0.55
    # step 5 pwd is passive (damped)
    assert scores[5] == 0.0  # explore->explore passive stays 0
    # step 6 (git show > /tmp/old.py) and step 7 (git clone) classify as mutate;
    # step 8 (last non-passive mutate edit_file) and step 9 (submit) get terminal_action_boost
    assert scores[6] >= 0.90  # explore -> mutate
    assert scores[8] >= 0.65
    assert scores[9] >= 0.85


def test_loop_and_pivot_ignores_passive_after_error_and_damps_passive_loops() -> None:
    steps = [
        TraceStep(kind="tool_call", tool_name="scroll_down", tool_args={"amount": 1}),
        TraceStep(kind="tool_call", tool_name="scroll_down", tool_args={"amount": 2}),
        TraceStep(kind="tool_call", tool_name="scroll_down", tool_args={"amount": 3}),
        TraceStep(kind="tool_call", tool_name="browser_click", tool_args={"ref": "missing"}, status="error"),
        TraceStep(kind="tool_call", tool_name="browser_snapshot", tool_args={}),
        TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://example.com/search"}),
    ]
    ctx = TraceContext(TraceDocument.from_steps(steps))
    scorer = LoopAndPivotScorer(passive_step_weight=0.20, loop_exit_weight=0.50)
    scores = scorer.score(ctx)

    # Passive loop exit at step 2 gets damped (0.50 * 1.0 * 0.20 = 0.10)
    assert scores[2] == pytest.approx(0.10)
    # Step 4 (browser_snapshot) after error must NOT consume pending error
    assert scores[4] == 0.0
    # Step 5 (browser_navigate) gets full pivot credit
    assert scores[5] == pytest.approx(1.0)


def test_output_novelty_scorer_rewards_new_information_and_damps_passive_and_errors() -> None:
    steps = [
        TraceStep(kind="thought", text="Initial thought should score zero."),
        TraceStep(
            kind="tool_call",
            tool_name="read_file",
            tool_args={"path": "src/a.py"},
            tool_output="def verify_token(leeway_seconds): return jwt.decode_claims()",
            status="ok",
        ),
        TraceStep(
            kind="tool_call",
            tool_name="read_file",
            tool_args={"path": "src/a_copy.py"},
            tool_output="def verify_token(leeway_seconds): return jwt.decode_claims()",
            status="ok",
        ),
        TraceStep(
            kind="tool_call",
            tool_name="browser_snapshot",
            tool_args={},
            tool_output="button navigation header footer container element_xyz",
            status="ok",
        ),
        TraceStep(
            kind="tool_call",
            tool_name="run_pytest",
            tool_args={"target": "tests/"},
            tool_output="AssertionError traceback failed_module_abc line_99",
            status="error",
        ),
        TraceStep(
            kind="tool_call",
            tool_name="git_show",
            tool_args={"rev": "ec3a18d"},
            tool_output="NotificationPresenterWin hex_encode_temp_filename win_notifier.cc",
            status="ok",
        ),
    ]
    ctx = TraceContext(TraceDocument.from_steps(steps))
    df_scorer = DataFlowScorer()
    nov_scorer = OutputNoveltyScorer(passive_step_weight=0.20, error_output_weight=0.25)

    _ = df_scorer.score(ctx)
    nov_scores = nov_scorer.score(ctx)

    # Reused DataFlow token cache key (no extra cache entry created)
    assert len([k for k in ctx.cached_keys() if k.startswith("dataflow_tokens::")]) == 1
    assert nov_scores[0] == 0.0  # thought step -> 0
    assert nov_scores[1] > 1.0  # novel identifiers
    assert nov_scores[2] == 0.0  # repeated output -> 0 novel tokens
    assert nov_scores[5] > nov_scores[3]  # terminal informative output beats damped passive snapshot
    assert nov_scores[5] > nov_scores[4]  # non-error novel output beats damped error output

