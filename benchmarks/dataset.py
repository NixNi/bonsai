"""Curated offline benchmark dataset (dev/test split) and JSONL loader."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Literal

from trace_compressor import TraceDocument, TraceStep


@dataclass(frozen=True)
class BenchmarkTrace:
    """Labeled benchmark trace with decision-point group ground truth and trap steps."""

    id: str
    split: Literal["dev", "test"]
    mode: Literal["fast", "tools_only", "hybrid"]
    domain: Literal["coding", "everyday"]
    document: TraceDocument
    must_keep_groups: tuple[tuple[int, ...], ...]
    must_avoid: frozenset[int] = field(default_factory=frozenset)


def _step_doc(*items: TraceStep | str) -> TraceDocument:
    steps = [
        item if isinstance(item, TraceStep) else TraceStep(text=item, kind="thought")
        for item in items
    ]
    return TraceDocument(steps=steps)


def _build_traces() -> list[BenchmarkTrace]:
    traces: list[BenchmarkTrace] = []

    # ------------------------------------------------------------------
    # FAST (6 traces: 3 dev, 3 test; RU + EN; coding + everyday)
    # ------------------------------------------------------------------
    traces.append(
        BenchmarkTrace(
            id="bench_fast_dev_01_ru_pg",
            split="dev",
            mode="fast",
            domain="coding",
            document=_step_doc(
                "Нужно снизить p99 задержки эндпоинта POST /orders после сегодняшнего релиза.",
                "Подождите, может быть контейнеры Kubernetes упираются в лимит памяти?",
                "Нет, графики RSS в норме.",
                "Профилировщик PostgreSQL показывает ожидание блокировок строк в таблице orders.",
                "Причина найдена: новая миграция добавила синхронный audit-триггер на каждый INSERT!",
                "Может стоит партиционировать таблицу прямо сейчас?",
                "Нет, партиционирование заблокирует продовую таблицу на несколько минут.",
                "Давайте подумаем.",
                "Принимаем решение: отключаем синхронный триггер и выносим аудит в RabbitMQ.",
                "После выката проверим метрику p99 и отсутствие пропущенных событий.",
            ),
            must_keep_groups=((3, 4), (6, 8)),
            must_avoid=frozenset({7}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_fast_dev_02_en_pip",
            split="dev",
            mode="fast",
            domain="coding",
            document=_step_doc(
                "The user asks for the pip command to install Python 3.10 itself.",
                "Okay, let me see.",
                "Wait, can pip install the Python interpreter binary?",
                "No! Pip installs Python packages into an existing environment, never Python itself.",
                "To switch Python versions locally, use pyenv, uv, or conda instead.",
                "Let me organize the explanation clearly.",
                "Maybe the user actually meant installing a specific library version like numpy==1.26?",
                "Recommend clarifying pyenv/uv for Python 3.10 vs pip for third-party packages.",
            ),
            must_keep_groups=((3,), (4, 6, 7)),
            must_avoid=frozenset({1, 5}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_fast_dev_03_en_aspirin",
            split="dev",
            mode="fast",
            domain="everyday",
            document=_step_doc(
                "The user wants a concise summary of common aspirin side effects.",
                "Okay, let me recall.",
                "Aspirin is a nonsteroidal anti-inflammatory drug (NSAID) that inhibits COX enzymes.",
                "The most common side effects involve gastrointestinal irritation, heartburn, and bleeding risk.",
                "I should make sure my answer is easy to read.",
                "Rare but serious reactions include bronchospasm, allergies, and Reye's syndrome in children.",
                "Use bullet points for clarity.",
                "Advise consulting a physician before chronic daily aspirin use.",
            ),
            must_keep_groups=((2, 3), (5, 7)),
            must_avoid=frozenset({1, 4, 6}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_fast_test_01_en_algo",
            split="test",
            mode="fast",
            domain="coding",
            document=_step_doc(
                "Task: find longest subarray with sum equal to k when negative numbers may appear.",
                "Wait, does a standard sliding window handle negative numbers reliably?",
                "No, negative integers break monotonicity, so shrinking the left pointer fails!",
                "Pivot to prefix sums instead of sliding window.",
                "Let me think.",
                "Store prefix_sum counts in a hash map so lookup of (current_sum - k) takes O(1) time.",
                "Initialize the hash map with {0: 1} to handle subarrays starting at index 0.",
                "Decision: implement single-pass O(N) prefix-sum hash map and test negative edge cases.",
            ),
            must_keep_groups=((2, 3), (5, 6, 7)),
            must_avoid=frozenset({4}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_fast_test_02_ru_cuda",
            split="test",
            mode="fast",
            domain="coding",
            document=_step_doc(
                "Пользователь получает CUDA out of memory при аллокации менее 20 МБ на Linux.",
                "Давайте разберём вопросы по порядку.",
                "На старой архитектуре без конкурентных ядер память распределяется последовательно?",
                "Ключевой факт: cuMemGetInfo возвращает суммарную свободную память, а не максимальный непрерывный блок.",
                "Из-за фрагментации кучи частые cudaMalloc/cudaFree не дают выделить даже небольшой буфер.",
                "Нужно писать понятно и структурировано.",
                "Решение: перейти на пул памяти или преаллоцировать буферы один раз при старте.",
            ),
            must_keep_groups=((3, 4), (6,)),
            must_avoid=frozenset({1, 5}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_fast_test_03_ru_photo",
            split="test",
            mode="fast",
            domain="everyday",
            document=_step_doc(
                "Нужно убрать блики при съёмке глянцевой плоской поверхности.",
                "Хм, как же это лучше сделать?",
                "Наклон камеры под углом убирает прямое зеркальное отражение, но даёт перспективные искажения.",
                "Правильнее поставить рассеянный свет под 45 градусов к поверхности по схеме репродукции.",
                "Циркулярный поляризационный фильтр (CPL) дополнительно гасит неметаллические отражения.",
                "Надо оформить всё списком.",
                "Итог: комбинируем мягкий боковой свет под 45 градусов и CPL-фильтр на объективе.",
            ),
            must_keep_groups=((2, 3), (4, 6)),
            must_avoid=frozenset({1, 5}),
        )
    )

    # ------------------------------------------------------------------
    # TOOLS_ONLY (6 traces: 3 dev, 3 test; coding + browser)
    # ------------------------------------------------------------------
    traces.append(
        BenchmarkTrace(
            id="bench_tools_dev_01_auth",
            split="dev",
            mode="tools_only",
            domain="coding",
            document=_step_doc(
                TraceStep(kind="tool_call", tool_name="list_files", tool_args={"dir": "src/"}, tool_output="src/api/ src/auth/"),
                TraceStep(kind="tool_call", tool_name="grep_code", tool_args={"q": "dead_token", "path": "src/api/"}, tool_output="No matches"),
                TraceStep(kind="tool_call", tool_name="grep_code", tool_args={"q": "verify_jwt", "path": "src/auth/"}, tool_output="src/auth/jwt.py:42 def verify_jwt(leeway=0)"),
                TraceStep(kind="tool_call", tool_name="read_file", tool_args={"path": "src/auth/jwt.py"}, tool_output="strict_exp_check leeway=0"),
                TraceStep(kind="tool_call", tool_name="edit_file", tool_args={"path": "src/auth/jwt.py", "target": "leeway=0", "replacement": "leeway=5"}, tool_output="Updated jwt.py"),
                TraceStep(kind="tool_call", tool_name="run_pytest", tool_args={"target": "tests/test_jwt.py"}, tool_output="AssertionError: expected clock_skew=10", status="error"),
                TraceStep(kind="tool_call", tool_name="edit_file", tool_args={"path": "src/auth/jwt.py", "target": "leeway=5", "replacement": "leeway=10"}, tool_output="Updated jwt.py"),
                TraceStep(kind="tool_call", tool_name="run_pytest", tool_args={"target": "tests/test_jwt.py"}, tool_output="3 passed in 0.14s", status="ok"),
            ),
            must_keep_groups=((2, 3), (4, 6), (7,)),
            must_avoid=frozenset({1, 5}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_tools_dev_02_loop_diff",
            split="dev",
            mode="tools_only",
            domain="coding",
            document=_step_doc(
                TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "cd /workspace/repo && pwd"}, tool_output="/workspace/repo"),
                TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "grep -rn poetry_foo src/"}, tool_output=""),
                TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "grep -rn poetry_bar src/ 2>/dev/null"}, tool_output=""),
                TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "grep -rn poetry_baz src/ | head -20"}, tool_output=""),
                TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "cd /workspace && git clone https://github.com/org/ohmyzsh.git"}, tool_output="Cloning into 'ohmyzsh'... done"),
                TraceStep(kind="tool_call", tool_name="read_file", tool_args={"path": "/workspace/ohmyzsh/plugins/poetry/poetry.plugin.zsh"}, tool_output="autoload -U _poetry"),
                TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "cd /workspace/ohmyzsh && git show 2614f529:plugins/poetry/README.md > /tmp/fixed.md && diff -u plugins/poetry/README.md /tmp/fixed.md"}, tool_output="+compdef _poetry poetry_completion_fix"),
            ),
            must_keep_groups=((4,), (5, 6)),
            must_avoid=frozenset({1, 2}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_tools_dev_03_browser",
            split="dev",
            mode="tools_only",
            domain="everyday",
            document=_step_doc(
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://jsonplaceholder.typicode.com"}, tool_output="JSONPlaceholder Home"),
                TraceStep(kind="tool_call", tool_name="browser_snapshot", tool_args={}, tool_output="links visible"),
                TraceStep(kind="tool_call", tool_name="browser_scroll", tool_args={"direction": "down"}, tool_output="scrolled"),
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://jsonplaceholder.typicode.com/users"}, tool_output="[{'id': 1, 'name': 'Leanne'}]"),
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://jsonplaceholder.typicode.com/posts"}, tool_output="[{'userId': 1, 'title': 'post'}]"),
                TraceStep(kind="tool_call", tool_name="browser_click", tool_args={"ref": "@bad"}, tool_output="Timeout", status="error"),
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://jsonplaceholder.typicode.com/todos"}, tool_output="[{'completed': false}]"),
                TraceStep(kind="tool_call", tool_name="browser_close", tool_args={}, tool_output="closed"),
            ),
            must_keep_groups=((0, 3), (4, 6)),
            must_avoid=frozenset({1, 2, 5}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_tools_test_01_swe_submit",
            split="test",
            mode="tools_only",
            domain="coding",
            document=_step_doc(
                TraceStep(kind="tool_call", tool_name="search_dir", tool_args={"query": "run_all_jobs"}, tool_output="dvc/command/experiments.py:518"),
                TraceStep(kind="tool_call", tool_name="open", tool_args={"path": "dvc/command/experiments.py"}, tool_output="if args.run_all and args.jobs is None:"),
                TraceStep(kind="tool_call", tool_name="scroll_down", tool_args={"lines": 50}, tool_output="lines 520..570"),
                TraceStep(kind="tool_call", tool_name="scroll_down", tool_args={"lines": 50}, tool_output="lines 570..620"),
                TraceStep(kind="tool_call", tool_name="edit", tool_args={"path": "dvc/command/experiments.py", "line": "518"}, tool_output="SyntaxError at line 518", status="error"),
                TraceStep(kind="tool_call", tool_name="edit", tool_args={"path": "dvc/command/experiments.py", "line": "519"}, tool_output="Patched dvc/command/experiments.py", status="ok"),
                TraceStep(kind="tool_call", tool_name="run_pytest", tool_args={"target": "tests/unit/command/test_experiments.py"}, tool_output="8 passed"),
                TraceStep(kind="tool_call", tool_name="submit", tool_args={}, tool_output="submitted"),
            ),
            must_keep_groups=((0, 1), (5,), (6, 7)),
            must_avoid=frozenset({2, 3, 4}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_tools_test_02_patch",
            split="test",
            mode="tools_only",
            domain="coding",
            document=_step_doc(
                TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "cd /workspace/repo && ls"}, tool_output="No repo found", status="error"),
                TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "cd /workspace/langflow && ls src/"}, tool_output="backend/"),
                TraceStep(kind="tool_call", tool_name="search_files", tool_args={"pattern": "agentic_experience", "path": "src/backend"}, tool_output="src/backend/api/router.py"),
                TraceStep(kind="tool_call", tool_name="search_files", tool_args={"pattern": "include_router", "path": "src/backend"}, tool_output="src/backend/api/router.py:42"),
                TraceStep(kind="tool_call", tool_name="read_file", tool_args={"path": "src/backend/api/router.py"}, tool_output="router_v1 = APIRouter(prefix='/v1')"),
                TraceStep(kind="tool_call", tool_name="patch", tool_args={"path": "src/backend/api/router.py", "old_string": "prefix='/v1'"}, tool_output="Patched router.py"),
            ),
            must_keep_groups=((1, 2), (5,)),
            must_avoid=frozenset({0}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_tools_test_03_hn_search",
            split="test",
            mode="tools_only",
            domain="everyday",
            document=_step_doc(
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://news.ycombinator.com"}, tool_output="Hacker News frontpage"),
                TraceStep(kind="tool_call", tool_name="browser_snapshot", tool_args={}, tool_output="30 stories"),
                TraceStep(kind="tool_call", tool_name="browser_scroll", tool_args={"direction": "down"}, tool_output="footer link Search"),
                TraceStep(kind="tool_call", tool_name="browser_vision", tool_args={"question": "Find search input"}, tool_output="API error", status="error"),
                TraceStep(kind="tool_call", tool_name="browser_click", tool_args={"ref": "@footer_search"}, tool_output="clicked Search"),
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://hn.algolia.com/"}, tool_output="HN Search powered by Algolia"),
                TraceStep(kind="tool_call", tool_name="browser_type", tool_args={"ref": "@q", "text": "trace compression"}, tool_output="12 matching posts"),
                TraceStep(kind="tool_call", tool_name="browser_snapshot", tool_args={}, tool_output="done"),
            ),
            must_keep_groups=((0,), (5, 6)),
            must_avoid=frozenset({1, 3, 7}),
        )
    )

    # ------------------------------------------------------------------
    # HYBRID (6 traces: 3 dev, 3 test; coding + everyday)
    # ------------------------------------------------------------------
    traces.append(
        BenchmarkTrace(
            id="bench_hyb_dev_01_wrong_repo",
            split="dev",
            mode="hybrid",
            domain="coding",
            document=_step_doc(
                TraceStep(kind="thought", text="The task asks to inspect PR #91158 in vercel/next.js."),
                TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "cd /workspace/repo && git log -n 5"}, tool_output="golang/go commits"),
                TraceStep(kind="thought", text="Aha: /workspace/repo is actually golang/go, not vercel/next.js! I need to fetch the PR diff directly."),
                TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "grep -rn buildComplete . 2>/dev/null"}, tool_output="No matches", status="error"),
                TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "curl -sL https://github.com/vercel/next.js/pull/91158.diff"}, tool_output="diff --git packages/next/src/build/build-complete.ts"),
                TraceStep(kind="tool_call", tool_name="read_file", tool_args={"path": "/tmp/build-complete.ts"}, tool_output="shouldUpgradeShells only when dynamic flag is true"),
                TraceStep(kind="thought", text="Conclusion: the PR restricts shell upgrades in build-complete.ts to dynamic partial-fallback paths."),
            ),
            must_keep_groups=((0, 2), (4,), (6,)),
            must_avoid=frozenset({3}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_hyb_dev_02_dvc_edit_thought",
            split="dev",
            mode="hybrid",
            domain="coding",
            document=_step_doc(
                TraceStep(kind="thought", text="Let's locate the `dvc exp run --run-all` CLI handling in dvc."),
                TraceStep(kind="tool_call", tool_name="find_file", tool_args={"pattern": "experiments.py"}, tool_output="dvc/command/experiments.py"),
                TraceStep(kind="tool_call", tool_name="search_dir", tool_args={"query": "run_all"}, tool_output="experiments.py:518"),
                TraceStep(kind="thought", text="Wait, when args.run_all is True and args.jobs is None, experiments fail to parallelize?"),
                TraceStep(kind="tool_call", tool_name="edit", tool_args={"path": "dvc/command/experiments.py", "target": "518"}, tool_output="IndentationError", status="error"),
                TraceStep(kind="tool_call", tool_name="edit", tool_args={"path": "dvc/command/experiments.py", "target": "519"}, tool_output="Updated jobs default when run_all=True"),
                TraceStep(kind="thought", text="Updated experiments.py so `--run-all` sets `jobs = 1` if omitted."),
                TraceStep(kind="tool_call", tool_name="submit", tool_args={}, tool_output="Changes submitted"),
            ),
            must_keep_groups=((1, 2), (5,), (6, 7)),
            must_avoid=frozenset({4}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_hyb_dev_03_wiki_nav",
            split="dev",
            mode="hybrid",
            domain="everyday",
            document=_step_doc(
                TraceStep(kind="thought", text="We need key facts and dates on machine learning optimization from Wikipedia."),
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://en.wikipedia.org/wiki/Gradient_descent"}, tool_output="Cauchy 1847 gradient descent"),
                TraceStep(kind="tool_call", tool_name="browser_snapshot", tool_args={}, tool_output="article text"),
                TraceStep(kind="thought", text="Let's navigate to Stochastic gradient descent and Adam to cover modern deep learning optimizers."),
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://en.wikipedia.org/wiki/Stochastic_gradient_descent"}, tool_output="Robbins and Monro 1951"),
                TraceStep(kind="tool_call", tool_name="browser_scroll", tool_args={"direction": "down"}, tool_output="more text"),
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://en.wikipedia.org/wiki/Adam_(optimization_algorithm)"}, tool_output="Kingma and Ba 2014 Adam"),
                TraceStep(kind="thought", text="Collected all three milestones: Cauchy 1847, Robbins-Monro 1951 SGD, and Kingma-Ba 2014 Adam."),
            ),
            must_keep_groups=((1,), (4, 6), (3, 7)),
            must_avoid=frozenset({2, 5}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_hyb_test_01_electron_patch",
            split="test",
            mode="hybrid",
            domain="coding",
            document=_step_doc(
                TraceStep(kind="thought", text="Goal: hex-encode Windows notification icon temp filenames in electron/electron."),
                TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "ls /workspace/electron"}, tool_output="Not found", status="error"),
                TraceStep(kind="thought", text="Need to clone electron or inspect commit ec3a18d first."),
                TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "cd /workspace/electron && git show ec3a18d"}, tool_output="notification_presenter_win.cc hex_encode"),
                TraceStep(kind="tool_call", tool_name="patch", tool_args={"path": "shell/browser/notifications/win/notification_presenter_win.cc", "old": "SaveIconToPath"}, tool_output="Patched SaveIconToPath with hex encoding"),
                TraceStep(kind="thought", text="Now verify with git diff that SaveIconToPath uses hex encoding cleanly."),
                TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "cd /workspace/electron && git diff HEAD"}, tool_output="+base::HexEncode(hash_bytes)"),
                TraceStep(kind="thought", text="Confirmed: SaveIconToPath fix is verified via git diff HEAD."),
            ),
            must_keep_groups=((3, 4), (6, 7)),
            must_avoid=frozenset({1}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_hyb_test_02_grep_dups",
            split="test",
            mode="hybrid",
            domain="coding",
            document=_step_doc(
                TraceStep(kind="thought", text="Need to locate typo 'intialized' in the cloned repository."),
                TraceStep(kind="tool_call", tool_name="search_files", tool_args={"pattern": "intialized", "path": "/workspace/repo"}, tool_output="No matches"),
                TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "grep -rn intialized /workspace/repo 2>/dev/null | head -20"}, tool_output=""),
                TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "grep -rni intialized /workspace/repo 2>/dev/null || true"}, tool_output=""),
                TraceStep(kind="thought", text="Wait, git remote shows TheAlgorithms/Python instead of facebook/react! Wrong repo was mounted."),
                TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "cd /workspace/repo && git remote -v"}, tool_output="origin https://github.com/TheAlgorithms/Python.git"),
                TraceStep(kind="thought", text="Report verified finding: /workspace/repo points to TheAlgorithms/Python, not facebook/react."),
            ),
            must_keep_groups=((4, 5), (6,)),
            must_avoid=frozenset(),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_hyb_test_03_browser_login",
            split="test",
            mode="hybrid",
            domain="everyday",
            document=_step_doc(
                TraceStep(kind="thought", text="Task: open books.toscrape.com, locate a login form, and report the result."),
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://books.toscrape.com"}, tool_output="All products | Books to Scrape"),
                TraceStep(kind="tool_call", tool_name="browser_snapshot", tool_args={}, tool_output="catalogue, categories, no login link"),
                TraceStep(kind="thought", text="No login button on the homepage; let me probe /login directly."),
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://books.toscrape.com/login"}, tool_output="404 Not Found", status="error"),
                TraceStep(kind="tool_call", tool_name="browser_scroll", tool_args={"direction": "down"}, tool_output="footer only"),
                TraceStep(kind="thought", text="Conclusion: books.toscrape.com is a static demo catalog without user authentication or login forms."),
            ),
            must_keep_groups=((1, 3), (6,)),
            must_avoid=frozenset({2, 4, 5}),
        )
    )

    return traces


def get_benchmark_traces(
    split: Literal["dev", "test", "all"] = "all",
    mode: Literal["fast", "tools_only", "hybrid"] | None = None,
) -> list[BenchmarkTrace]:
    """Return curated benchmark traces filtered by ``split`` and optional ``mode``."""
    traces = _build_traces()
    if split != "all":
        traces = [t for t in traces if t.split == split]
    if mode is not None:
        traces = [t for t in traces if t.mode == mode]
    return traces


def load_jsonl_traces(path: str | Path) -> list[BenchmarkTrace]:
    """Load user-supplied benchmark traces from a JSONL file."""
    src = Path(path)
    out: list[BenchmarkTrace] = []
    with src.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            steps = [TraceStep(**s) if isinstance(s, dict) else TraceStep(text=str(s)) for s in obj["steps"]]
            out.append(
                BenchmarkTrace(
                    id=str(obj.get("id", f"custom_{idx}")),
                    split=obj.get("split", "test"),
                    mode=obj.get("mode", "fast"),
                    domain=obj.get("domain", "coding"),
                    document=TraceDocument(steps=steps),
                    must_keep_groups=tuple(tuple(int(x) for x in g) for g in obj.get("must_keep_groups", [])),
                    must_avoid=frozenset(int(x) for x in obj.get("must_avoid", [])),
                )
            )
    return out
