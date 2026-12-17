"""Agent phase-transition scorer for tool-use and hybrid traces."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

import numpy as np

from ..context import TraceContext
from .base import BaseScorer, register_scorer

_EXPLORE_TOKENS = frozenset(
    {
        "read",
        "get",
        "search",
        "list",
        "ls",
        "grep",
        "find",
        "glob",
        "view",
        "open",
        "cat",
        "inspect",
        "fetch",
        "query",
        "lookup",
        "show",
        "stat",
        "tree",
        "diff",
        "log",
        "status",
        "head",
        "tail",
        "navigate",
        "snapshot",
        "scroll",
        "back",
        "screenshot",
        "browse",
        "visit",
        "crawl",
        "scrape",
        "extract",
        "recall",
        "memory",
        "session",
        "history",
    }
)
_MUTATE_TOKENS = frozenset(
    {
        "write",
        "edit",
        "create",
        "delete",
        "remove",
        "rm",
        "update",
        "patch",
        "replace",
        "insert",
        "append",
        "apply",
        "post",
        "put",
        "commit",
        "push",
        "deploy",
        "install",
        "modify",
        "set",
        "mkdir",
        "move",
        "mv",
        "rename",
        "save",
        "click",
        "type",
        "fill",
        "select",
        "submit",
        "press",
        "upload",
        "download",
        "schedule",
        "send",
        "todo",
        "plan",
        "delegate",
    }
)
_VERIFY_TOKENS = frozenset(
    {
        "test",
        "tests",
        "pytest",
        "unittest",
        "verify",
        "check",
        "lint",
        "eval",
        "validate",
        "assert",
        "build",
        "compile",
        "typecheck",
        "mypy",
        "ruff",
        "bench",
        "benchmark",
        "vision",
    }
)
_SHELL_TOOLS = frozenset(
    {
        "terminal",
        "bash",
        "shell",
        "sh",
        "zsh",
        "cmd",
        "exec",
        "run_command",
        "execute_command",
    }
)
_SHELL_VERIFY_RE = re.compile(
    r"(?:\bpytest\b|\bunittest\b|\bnpm\s+(?:run\s+)?test|\byarn\s+test|\bpnpm\s+test"
    r"|\bgo\s+test\b|\bcargo\s+test\b|\bjest\b|\bvitest\b|\bmocha\b|\bruff\b"
    r"|\bflake8\b|\bmypy\b|\beslint\b|\btsc\b|\ball\.bash\b|\bmake\s+(?:test|check)\b"
    r"|\bpython3?\b)",
    re.IGNORECASE,
)
_SHELL_MUTATE_RE = re.compile(
    r"(?:\bgit\s+(?:commit|push|apply|clone|checkout|switch|reset|stash)\b"
    r"|\bpatch\b|\bsed\s+-i\b|\btee\b|\brm\b|\bmv\b"
    r"|\bcp\b|\bmkdir\b|\btouch\b|\bnpm\s+install\b|\bpip\s+install\b"
    r"|\buv\s+pip\s+install\b|\bchmod\b"
    r"|(?:^|[^0-9>&])>{1,2}\s*(?!/dev/null\b)(?!&\d)[^\s;|&]+)",
    re.IGNORECASE,
)
_SHELL_EXPLORE_RE = re.compile(
    r"(?:\bls\b|\bpwd\b|\bcd\b|\bcat\b|\bhead\b|\btail\b|\bgrep\b|\brg\b|\bfind\b"
    r"|\bwc\b|\bgit\s+(?:log|status|diff|remote|branch)\b|\bwhich\b|\benv\b"
    r"|\bcurl\b|\btree\b|\bstat\b)",
    re.IGNORECASE,
)
_PASSIVE_TOOL_TOKENS = frozenset({"scroll", "snapshot", "pwd"})
_SHELL_PASSIVE_RE = re.compile(r"^\s*pwd(?:\s+-[LP])?\s*$", re.IGNORECASE)
_TERMINAL_ACTION_TOKENS = frozenset({"submit", "finish", "complete", "done"})
_NAV_TOOL_TOKENS = frozenset({"navigate", "goto", "visit"})
_DEFAULT_TRANSITION_WEIGHTS: dict[str, float] = {
    "explore->mutate": 1.0,
    "verify->mutate": 0.95,
    "mutate->verify": 0.90,
    "verify->explore": 0.75,
    "explore->verify": 0.70,
    "mutate->explore": 0.65,
}
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_SEP_SPLIT_RE = re.compile(r"[_\-./:\s]+")


def _tokenize_tool_name(tool_name: str) -> list[str]:
    spaced = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", tool_name.strip())
    return [tok.lower() for tok in _SEP_SPLIT_RE.split(spaced) if tok]


def _extract_shell_command(tool_args: dict[str, Any] | None) -> str:
    if not tool_args:
        return ""
    for key in ("command", "cmd", "script", "code"):
        val = tool_args.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _classify_shell_command(tool_args: dict[str, Any] | None) -> str:
    cmd_text = _extract_shell_command(tool_args)
    if not cmd_text:
        return "other"

    if _SHELL_VERIFY_RE.search(cmd_text):
        return "verify"
    if _SHELL_MUTATE_RE.search(cmd_text):
        return "mutate"
    if _SHELL_EXPLORE_RE.search(cmd_text):
        return "explore"
    return "other"


def is_passive_tool_step(
    tool_name: str | None,
    tool_args: dict[str, Any] | None = None,
) -> bool:
    """Return True for low-signal passive inspection/navigation calls (scroll/snapshot/pwd)."""
    if not tool_name or not tool_name.strip():
        return False
    tokens = set(_tokenize_tool_name(tool_name))
    if tokens & _PASSIVE_TOOL_TOKENS:
        return True
    normalized = tool_name.strip().lower()
    if normalized in _SHELL_TOOLS:
        cmd_text = _extract_shell_command(tool_args)
        if cmd_text and _SHELL_PASSIVE_RE.match(cmd_text):
            return True
    return False


def _extract_url_signature(
    tool_name: str | None,
    tool_args: dict[str, Any] | None,
) -> tuple[str, str] | None:
    if not tool_args:
        return None
    tool_tokens = set(_tokenize_tool_name(tool_name)) if tool_name else set()
    is_nav_tool = bool(tool_tokens & _NAV_TOOL_TOKENS)

    for key in ("url", "uri", "href"):
        val = tool_args.get(key)
        if not isinstance(val, str):
            continue
        raw = val.strip()
        if not raw:
            continue
        low = raw.lower()
        if low.startswith(("http://", "https://")):
            parsed = urlparse(raw)
            return (parsed.netloc.lower(), parsed.path.rstrip("/") or "/")
        if is_nav_tool and ("/" in raw or "." in raw):
            if raw.startswith("/"):
                parsed = urlparse(raw)
                return ("", parsed.path.rstrip("/") or "/")
            parsed = urlparse(f"https://{raw}")
            return (parsed.netloc.lower(), parsed.path.rstrip("/") or "/")
    return None


def classify_tool_phase(
    tool_name: str | None,
    phase_mapping: dict[str, str] | None = None,
) -> str:
    """Classify a tool name into ``explore``, ``mutate``, ``verify``, or ``other``."""
    if not tool_name or not tool_name.strip():
        return "other"

    normalized = tool_name.strip().lower()
    if phase_mapping and normalized in phase_mapping:
        return phase_mapping[normalized]

    tokens = _tokenize_tool_name(tool_name)
    token_set = set(tokens)

    if token_set & _VERIFY_TOKENS:
        return "verify"
    if token_set & _MUTATE_TOKENS:
        return "mutate"
    if token_set & _EXPLORE_TOKENS:
        return "explore"
    if "run" in token_set or "exec" in token_set or "execute" in token_set:
        return "verify"
    return "other"


def classify_step_phase(
    tool_name: str | None,
    tool_args: dict[str, Any] | None = None,
    phase_mapping: dict[str, str] | None = None,
) -> str:
    """Classify a tool step using ``phase_mapping``, shell commands, and tool name."""
    if not tool_name or not tool_name.strip():
        return "other"

    normalized = tool_name.strip().lower()
    if phase_mapping and normalized in phase_mapping:
        return phase_mapping[normalized]

    if normalized in _SHELL_TOOLS:
        shell_phase = _classify_shell_command(tool_args)
        if shell_phase != "other":
            return shell_phase

    return classify_tool_phase(tool_name, phase_mapping)


@register_scorer
class PhaseTransitionScorer(BaseScorer):
    """Highlights phase transitions in agent tool usage (explore -> mutate -> verify).

    Returns ``0.0`` for pure text ``thought`` steps and consecutive calls within the
    same phase; assigns high scores when the agent shifts into a new phase.
    """

    name = "phase_transition"
    supported_kinds = frozenset({"tool_call", "tool_result"})

    def __init__(
        self,
        phase_mapping: dict[str, str] | None = None,
        transition_weights: dict[str, float] | None = None,
        entry_score: float = 0.4,
        passive_step_weight: float = 0.25,
        url_shift_score: float = 0.55,
        terminal_action_boost: float = 0.0,
    ) -> None:
        if not 0.0 <= entry_score <= 1.0:
            raise ValueError(f"entry_score must be in [0, 1], got {entry_score}")
        if not 0.0 <= passive_step_weight <= 1.0:
            raise ValueError(
                f"passive_step_weight must be in [0, 1], got {passive_step_weight}"
            )
        if not 0.0 <= url_shift_score <= 1.0:
            raise ValueError(
                f"url_shift_score must be in [0, 1], got {url_shift_score}"
            )
        if not 0.0 <= terminal_action_boost <= 1.0:
            raise ValueError(
                "terminal_action_boost must be in [0, 1], "
                f"got {terminal_action_boost}"
            )

        self.phase_mapping: dict[str, str] = {
            k.strip().lower(): v.strip().lower()
            for k, v in (phase_mapping or {}).items()
        }
        self.transition_weights: dict[str, float] = dict(_DEFAULT_TRANSITION_WEIGHTS)
        if transition_weights:
            for k, v in transition_weights.items():
                self.transition_weights[str(k)] = float(v)
        self.entry_score = float(entry_score)
        self.passive_step_weight = float(passive_step_weight)
        self.url_shift_score = float(url_shift_score)
        self.terminal_action_boost = float(terminal_action_boost)

    def _cache_key(self) -> str:
        if not self.phase_mapping:
            return "tool_phases::v3::default"
        sig = ",".join(f"{k}={v}" for k, v in sorted(self.phase_mapping.items()))
        return f"tool_phases::v3::{sig}"

    def score(self, ctx: TraceContext) -> np.ndarray:
        """Score tool steps by phase transitions."""
        n = ctx.num_steps
        if n == 0:
            return np.empty(0, dtype=np.float64)

        steps = ctx.steps
        phases: list[str | None] = ctx.get_or_compute(
            self._cache_key(),
            lambda: [
                classify_step_phase(step.tool_name, step.tool_args, self.phase_mapping)
                if step.kind != "thought" and step.tool_name
                else None
                for step in steps
            ],
        )

        scores = np.zeros(n, dtype=np.float64)
        last_phase: str | None = None
        last_url_sig: tuple[str, str] | None = None

        for i, phase in enumerate(phases):
            if phase is None:
                continue

            step = steps[i]
            passive = is_passive_tool_step(step.tool_name, step.tool_args)

            if last_phase is None:
                base = self.entry_score
            elif phase != last_phase:
                key = f"{last_phase}->{phase}"
                base = float(self.transition_weights.get(key, 0.60))
            else:
                base = 0.0

            if passive:
                scores[i] = base * self.passive_step_weight
                if self.passive_step_weight >= 1.0:
                    last_phase = phase
                continue

            scores[i] = base
            last_phase = phase

            if self.url_shift_score > 0.0:
                url_sig = _extract_url_signature(step.tool_name, step.tool_args)
                if url_sig is not None:
                    if last_url_sig is not None and url_sig != last_url_sig:
                        shift = (
                            self.url_shift_score
                            if url_sig[0] != last_url_sig[0]
                            else 0.75 * self.url_shift_score
                        )
                        scores[i] = max(scores[i], shift)
                    last_url_sig = url_sig

        if self.terminal_action_boost > 0.0:
            last_mutate_idx: int | None = None
            for i, phase in enumerate(phases):
                if phase is None:
                    continue
                step = steps[i]
                if step.status == "error":
                    continue
                passive = is_passive_tool_step(step.tool_name, step.tool_args)
                is_terminal = bool(
                    step.tool_name
                    and (set(_tokenize_tool_name(step.tool_name)) & _TERMINAL_ACTION_TOKENS)
                )
                if is_terminal:
                    scores[i] = max(
                        scores[i], max(0.85, self.terminal_action_boost)
                    )
                elif phase == "mutate" and not passive:
                    last_mutate_idx = i
            if last_mutate_idx is not None:
                scores[last_mutate_idx] = max(
                    scores[last_mutate_idx], self.terminal_action_boost
                )

        return scores

    @classmethod
    def from_config(cls, params: dict[str, Any] | None = None) -> PhaseTransitionScorer:
        return cls(**(params or {}))
