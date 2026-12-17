"""Curated offline benchmark dataset (EN/RU/ZH, dev/test split) and JSONL loader."""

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
    language: Literal["en", "ru", "zh"] = "en"


def _step_doc(*items: TraceStep | str) -> TraceDocument:
    steps = [
        item if isinstance(item, TraceStep) else TraceStep(text=item, kind="thought")
        for item in items
    ]
    return TraceDocument(steps=steps)


def _build_traces() -> list[BenchmarkTrace]:
    traces: list[BenchmarkTrace] = []

    # ------------------------------------------------------------------
    # FAST (12 traces: 6 dev, 6 test; EN=4, RU=4, ZH=4; coding + everyday)
    # ------------------------------------------------------------------
    traces.append(
        BenchmarkTrace(
            id="bench_fast_dev_01_ru_pg",
            split="dev",
            mode="fast",
            domain="coding",
            language="ru",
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
            language="en",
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
            language="en",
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
            id="bench_fast_dev_04_ru_sleep",
            split="dev",
            mode="fast",
            domain="everyday",
            language="ru",
            document=_step_doc(
                "Пользователь жалуется, что просыпается уставшим при 8 часах сна.",
                "Хм, нужно перечислить причины?",
                "Возможно дело в позднем кофеине или сбитом циркадном ритме из-за экрана перед сном.",
                "Кроме того, фрагментация сна при апноэ резко снижает долю глубокой фазы.",
                "Давайте структурируем ответ.",
                "Первым шагом стоит зафиксировать время подъёма и убрать синий свет за час до сна.",
                "Если храп и дневная сонливость сохраняются, нужно рекомендовать полисомнографию у сомнолога.",
                "Сделаем краткий список.",
                "Итог: сочетаем гигиену сна, ограничение кофеина после 14:00 и скрининг на апноэ.",
            ),
            must_keep_groups=((2, 3), (5, 6, 8)),
            must_avoid=frozenset({1, 4, 7}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_fast_dev_05_zh_redis",
            split="dev",
            mode="fast",
            domain="coding",
            language="zh",
            document=_step_doc(
                "线上秒杀活动开始后，商品详情接口出现大面积超时。",
                "让我想想。",
                "是不是Redis带宽打满了，还是发生了缓存雪崩？",
                "监控显示同一秒有大量热点Key同时过期，穿透请求直接打垮了MySQL连接池！",
                "如果只是单纯把过期时间统一调长，热点数据更新后会长期出现脏读。",
                "我需要把答案写清楚。",
                "更稳妥的方案是：为TTL增加随机抖动，并使用互斥锁或逻辑过期在后台异步重建缓存。",
                "结论：采用随机TTL抖动加逻辑过期方案，保护MySQL并避免脏数据长期存在。",
            ),
            must_keep_groups=((3, 4), (6, 7)),
            must_avoid=frozenset({1, 5}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_fast_dev_06_zh_tea",
            split="dev",
            mode="fast",
            domain="everyday",
            language="zh",
            document=_step_doc(
                "用户询问为什么手冲绿茶总是有明显的苦涩味。",
                "嗯，我想一下。",
                "是不是茶叶放太多，或者浸泡时间太长？",
                "关键原因：绿茶未经过发酵，用100度沸水直接冲泡会迅速溶出过多茶多酚和咖啡碱！",
                "如果先把水晾到80到85摄氏度，涩味就能大幅降低。",
                "整理一下回答。",
                "另外采用高水温短浸泡或盖碗快出汤也能控制苦涩物质释放。",
                "最终建议：将水温控制在80-85°C，投茶量按1:50，首泡45秒内出汤。",
            ),
            must_keep_groups=((3, 4), (6, 7)),
            must_avoid=frozenset({1, 5}),
        )
    )

    traces.append(
        BenchmarkTrace(
            id="bench_fast_test_01_en_algo",
            split="test",
            mode="fast",
            domain="coding",
            language="en",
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
            language="ru",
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
            language="ru",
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
    traces.append(
        BenchmarkTrace(
            id="bench_fast_test_04_en_k8s",
            split="test",
            mode="fast",
            domain="coding",
            language="en",
            document=_step_doc(
                "A Kubernetes worker pod keeps entering CrashLoopBackOff with exit code 137.",
                "Let me think about common causes.",
                "Could exit code 137 be an unhandled Python exception or missing config?",
                "No! Exit code 137 means SIGKILL (128 + 9), which on Kubernetes almost always indicates an OOMKill by cgroups.",
                "Inspecting pod metrics shows RSS spikes whenever pandas reads full CSV exports into memory.",
                "I should summarize the fix cleanly.",
                "Stream CSV chunks with chunksize=50000 and set container memory limit to 2Gi with matching GOMEMLIMIT/worker caps.",
                "Decision: switch batch loader to streaming chunks and raise pod memory limit to 2Gi.",
            ),
            must_keep_groups=((3, 4), (6, 7)),
            must_avoid=frozenset({1, 5}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_fast_test_05_zh_sql",
            split="test",
            mode="fast",
            domain="coding",
            language="zh",
            document=_step_doc(
                "订单导出功能在数据量超过百万行后，分页查询越往后越慢。",
                "嗯，我看看。",
                "是不是应该直接给所有查询字段都加上联合索引？",
                "核心问题不在筛选字段，而在于 OFFSET 1000000 会扫描并丢弃前面一百万条记录！",
                "改用基于主键ID或创建时间的游标分页，就能直接利用B+树索引定位起点。",
                "注意保持条理清晰。",
                "如果前端必须跳页展示，可以先延迟关联查出目标主键再回表取完整字段。",
                "最终方案：主列表全部改为游标分页，导出任务走异步流式游标读取。",
            ),
            must_keep_groups=((3, 4), (6, 7)),
            must_avoid=frozenset({1, 5}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_fast_test_06_zh_ergo",
            split="test",
            mode="fast",
            domain="everyday",
            language="zh",
            document=_step_doc(
                "长期居家使用笔记本办公，最近出现明显的颈椎酸痛和手腕发麻。",
                "让我想一想。",
                "只换一把更贵的软靠背椅子就能彻底解决吗？",
                "问题根源在于笔记本屏幕过低导致长期低头前倾，同时桌面过高手腕悬空压迫正中神经！",
                "必须把屏幕与键盘物理分离：用支架抬高屏幕至视线平齐，外接独立键盘和鼠标。",
                "我来分点整理建议。",
                "桌面高度应让小臂与地面平行，双脚平踩地面或踏板，每45分钟起身拉伸一次。",
                "决定优先调整外接键鼠与显示器高度，配合定时起身活动，而不是只换软椅。",
            ),
            must_keep_groups=((3, 4), (6, 7)),
            must_avoid=frozenset({1, 5}),
        )
    )

    # ------------------------------------------------------------------
    # TOOLS_ONLY (12 traces: 6 dev, 6 test; EN=6, RU=2, ZH=4; coding + everyday)
    # ------------------------------------------------------------------
    traces.append(
        BenchmarkTrace(
            id="bench_tools_dev_01_auth",
            split="dev",
            mode="tools_only",
            domain="coding",
            language="en",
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
            language="en",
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
            language="en",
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
            id="bench_tools_dev_04_ru_celery",
            split="dev",
            mode="tools_only",
            domain="coding",
            language="ru",
            document=_step_doc(
                TraceStep(kind="tool_call", tool_name="list_files", tool_args={"dir": "workers/"}, tool_output="workers/mailer.py workers/billing.py"),
                TraceStep(kind="tool_call", tool_name="grep_code", tool_args={"q": "retry_backoff", "path": "workers/mailer.py"}, tool_output="Совпадений не найдено"),
                TraceStep(kind="tool_call", tool_name="grep_code", tool_args={"q": "send_invoice_task", "path": "workers/billing.py"}, tool_output="workers/billing.py:88 max_retries=0"),
                TraceStep(kind="tool_call", tool_name="read_file", tool_args={"path": "workers/billing.py"}, tool_output="autoretry_for=(), max_retries=0"),
                TraceStep(kind="tool_call", tool_name="edit_file", tool_args={"path": "workers/billing.py", "target": "max_retries=0", "replacement": "max_retries=3"}, tool_output="Обновлен workers/billing.py"),
                TraceStep(kind="tool_call", tool_name="run_pytest", tool_args={"target": "tests/test_billing_worker.py"}, tool_output="AssertionError: expected exponential backoff", status="error"),
                TraceStep(kind="tool_call", tool_name="edit_file", tool_args={"path": "workers/billing.py", "target": "autoretry_for=()", "replacement": "autoretry_for=(TimeoutError,), retry_backoff=True"}, tool_output="Обновлен workers/billing.py"),
                TraceStep(kind="tool_call", tool_name="run_pytest", tool_args={"target": "tests/test_billing_worker.py"}, tool_output="5 passed in 0.22s", status="ok"),
            ),
            must_keep_groups=((2, 3), (4, 6), (7,)),
            must_avoid=frozenset({1, 5}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_tools_dev_05_zh_inventory",
            split="dev",
            mode="tools_only",
            domain="coding",
            language="zh",
            document=_step_doc(
                TraceStep(kind="tool_call", tool_name="list_files", tool_args={"dir": "services/"}, tool_output="services/inventory.py services/cart.py"),
                TraceStep(kind="tool_call", tool_name="grep_code", tool_args={"q": "legacy_stock", "path": "services/cart.py"}, tool_output="未找到匹配"),
                TraceStep(kind="tool_call", tool_name="grep_code", tool_args={"q": "deduct_stock", "path": "services/inventory.py"}, tool_output="services/inventory.py:64 def deduct_stock(sku_id, qty)"),
                TraceStep(kind="tool_call", tool_name="read_file", tool_args={"path": "services/inventory.py"}, tool_output="UPDATE stock SET qty = qty - :qty WHERE sku_id = :sku_id"),
                TraceStep(kind="tool_call", tool_name="edit_file", tool_args={"path": "services/inventory.py", "target": "WHERE sku_id = :sku_id", "replacement": "WHERE sku_id = :sku_id AND qty >= :qty"}, tool_output="已更新 inventory.py"),
                TraceStep(kind="tool_call", tool_name="run_pytest", tool_args={"target": "tests/test_inventory.py"}, tool_output="ValueError: 并发扣减测试未返回False", status="error"),
                TraceStep(kind="tool_call", tool_name="edit_file", tool_args={"path": "services/inventory.py", "target": "return True", "replacement": "return cursor.rowcount == 1"}, tool_output="已更新 inventory.py 返回rowcount校验"),
                TraceStep(kind="tool_call", tool_name="run_pytest", tool_args={"target": "tests/test_inventory.py"}, tool_output="6 passed in 0.19s", status="ok"),
            ),
            must_keep_groups=((2, 3), (4, 6), (7,)),
            must_avoid=frozenset({1, 5}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_tools_dev_06_zh_train_ticket",
            split="dev",
            mode="tools_only",
            domain="everyday",
            language="zh",
            document=_step_doc(
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://travel.example.cn"}, tool_output="火车票查询首页"),
                TraceStep(kind="tool_call", tool_name="browser_snapshot", tool_args={}, tool_output="出发地/目的地输入框可见"),
                TraceStep(kind="tool_call", tool_name="browser_scroll", tool_args={"direction": "down"}, tool_output="已滚动到底部公告"),
                TraceStep(kind="tool_call", tool_name="browser_type", tool_args={"ref": "@from", "text": "北京南"}, tool_output="已输入出发站 北京南"),
                TraceStep(kind="tool_call", tool_name="browser_type", tool_args={"ref": "@to", "text": "上海虹桥"}, tool_output="已输入到达站 上海虹桥"),
                TraceStep(kind="tool_call", tool_name="browser_click", tool_args={"ref": "@old_btn"}, tool_output="Element detached", status="error"),
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://travel.example.cn/search?from=BJP&to=AOH&fast=1"}, tool_output="G17次 09:00-13:28 二等座有票 ¥553"),
                TraceStep(kind="tool_call", tool_name="browser_close", tool_args={}, tool_output="已关闭浏览器"),
            ),
            must_keep_groups=((0, 3), (6,)),
            must_avoid=frozenset({1, 2, 5}),
        )
    )

    traces.append(
        BenchmarkTrace(
            id="bench_tools_test_01_swe_submit",
            split="test",
            mode="tools_only",
            domain="coding",
            language="en",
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
            language="en",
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
            language="en",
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
    traces.append(
        BenchmarkTrace(
            id="bench_tools_test_04_ru_flights",
            split="test",
            mode="tools_only",
            domain="everyday",
            language="ru",
            document=_step_doc(
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://flights.example.ru"}, tool_output="Поиск авиабилетов"),
                TraceStep(kind="tool_call", tool_name="browser_snapshot", tool_args={}, tool_output="форма поиска и баннер"),
                TraceStep(kind="tool_call", tool_name="browser_scroll", tool_args={"direction": "down"}, tool_output="прокручено"),
                TraceStep(kind="tool_call", tool_name="browser_type", tool_args={"ref": "@route", "text": "Москва Казань 20 мая"}, tool_output="найдено 14 прямых рейсов"),
                TraceStep(kind="tool_call", tool_name="browser_click", tool_args={"ref": "@promo_popup"}, tool_output="Element not clickable", status="error"),
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://flights.example.ru/results?from=MOW&to=KZN&baggage=1"}, tool_output="Лучший тариф 4890 RUB с багажом"),
                TraceStep(kind="tool_call", tool_name="browser_close", tool_args={}, tool_output="сессия завершена"),
            ),
            must_keep_groups=((0, 3), (5,)),
            must_avoid=frozenset({1, 2, 4}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_tools_test_05_zh_ratelimit",
            split="test",
            mode="tools_only",
            domain="coding",
            language="zh",
            document=_step_doc(
                TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "cd /workspace/bad_dir && ls"}, tool_output="No such file or directory", status="error"),
                TraceStep(kind="tool_call", tool_name="search_files", tool_args={"pattern": "token_bucket", "path": "gateway/"}, tool_output="gateway/ratelimit.py"),
                TraceStep(kind="tool_call", tool_name="read_file", tool_args={"path": "gateway/ratelimit.py"}, tool_output="burst_capacity = 0"),
                TraceStep(kind="tool_call", tool_name="scroll_down", tool_args={"lines": 40}, tool_output="lines 41..80"),
                TraceStep(kind="tool_call", tool_name="patch", tool_args={"path": "gateway/ratelimit.py", "old_string": "burst_capacity = 0", "new_string": "burst_capacity = max(1, rate * 2)"}, tool_output="已修复 gateway/ratelimit.py"),
                TraceStep(kind="tool_call", tool_name="run_pytest", tool_args={"target": "tests/test_ratelimit.py"}, tool_output="4 passed in 0.11s", status="ok"),
                TraceStep(kind="tool_call", tool_name="submit", tool_args={}, tool_output="已提交修复补丁"),
            ),
            must_keep_groups=((1, 2), (4,), (5, 6)),
            must_avoid=frozenset({0, 3}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_tools_test_06_zh_museum",
            split="test",
            mode="tools_only",
            domain="everyday",
            language="zh",
            document=_step_doc(
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://museum.example.cn"}, tool_output="国家博物馆官网首页"),
                TraceStep(kind="tool_call", tool_name="browser_snapshot", tool_args={}, tool_output="导航栏 展览 预约"),
                TraceStep(kind="tool_call", tool_name="browser_scroll", tool_args={"direction": "down"}, tool_output="底部版权信息"),
                TraceStep(kind="tool_call", tool_name="browser_click", tool_args={"ref": "@ticket_missing"}, tool_output="Timeout", status="error"),
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://museum.example.cn/tickets/notice"}, tool_output="每周一闭馆，提前7天早8点放票"),
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://museum.example.cn/exhibitions/bronze"}, tool_output="古代青铜器特展 免费预约入场"),
                TraceStep(kind="tool_call", tool_name="browser_close", tool_args={}, tool_output="closed"),
            ),
            must_keep_groups=((0,), (4, 5)),
            must_avoid=frozenset({1, 2, 3}),
        )
    )

    # ------------------------------------------------------------------
    # HYBRID (12 traces: 6 dev, 6 test; EN=6, RU=2, ZH=4; coding + everyday)
    # ------------------------------------------------------------------
    traces.append(
        BenchmarkTrace(
            id="bench_hyb_dev_01_wrong_repo",
            split="dev",
            mode="hybrid",
            domain="coding",
            language="en",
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
            language="en",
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
            language="en",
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
            id="bench_hyb_dev_04_ru_billing",
            split="dev",
            mode="hybrid",
            domain="coding",
            language="ru",
            document=_step_doc(
                TraceStep(kind="thought", text="Нужно исправить округление скидки в модуле расчёта счетов."),
                TraceStep(kind="tool_call", tool_name="search_files", tool_args={"pattern": "apply_discount", "path": "billing/"}, tool_output="billing/calc.py:34"),
                TraceStep(kind="tool_call", tool_name="read_file", tool_args={"path": "billing/calc.py"}, tool_output="total = round(price * 0.85, 2)"),
                TraceStep(kind="thought", text="Ага, float `round` даёт погрешность в копейках; переходим на `Decimal` с `ROUND_HALF_UP`!"),
                TraceStep(kind="tool_call", tool_name="edit_file", tool_args={"path": "billing/calc.py", "target": "round(price * 0.85, 2)"}, tool_output="SyntaxError: missing paren", status="error"),
                TraceStep(kind="tool_call", tool_name="edit_file", tool_args={"path": "billing/calc.py", "target": "Decimal(price) * Decimal('0.85')"}, tool_output="Updated billing/calc.py"),
                TraceStep(kind="tool_call", tool_name="run_pytest", tool_args={"target": "tests/test_billing.py"}, tool_output="7 passed in 0.12s", status="ok"),
                TraceStep(kind="thought", text="Итог: расчёт скидки переведён на Decimal ROUND_HALF_UP и проверен тестами."),
            ),
            must_keep_groups=((1, 3), (5, 6), (7,)),
            must_avoid=frozenset({4}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_hyb_dev_05_zh_grpc_timeout",
            split="dev",
            mode="hybrid",
            domain="coding",
            language="zh",
            document=_step_doc(
                TraceStep(kind="thought", text="用户反馈支付网关的 gRPC 客户端经常抛出 DEADLINE_EXCEEDED 异常。"),
                TraceStep(kind="tool_call", tool_name="search_files", tool_args={"pattern": "payment_stub", "path": "services/"}, tool_output="services/pay_client.py:29"),
                TraceStep(kind="tool_call", tool_name="read_file", tool_args={"path": "services/pay_client.py"}, tool_output="timeout=0.05  # 50ms hardcoded"),
                TraceStep(kind="thought", text="原来如此：超时时间被硬编码为50毫秒，而在高峰期TLS握手就会超过该阈值！"),
                TraceStep(kind="tool_call", tool_name="patch", tool_args={"path": "services/pay_client.py", "old_string": "timeout=0.05"}, tool_output="YAML config key missing", status="error"),
                TraceStep(kind="tool_call", tool_name="patch", tool_args={"path": "services/pay_client.py", "old_string": "timeout=0.05", "new_string": "timeout=settings.GRPC_TIMEOUT_SEC"}, tool_output="已修改 services/pay_client.py"),
                TraceStep(kind="tool_call", tool_name="run_pytest", tool_args={"target": "tests/test_pay_client.py"}, tool_output="6 passed in 0.15s", status="ok"),
                TraceStep(kind="thought", text="结论：已将硬编码的50ms超时改为可配置参数 GRPC_TIMEOUT_SEC，测试全部通过。"),
            ),
            must_keep_groups=((1, 3), (5, 6), (7,)),
            must_avoid=frozenset({4}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_hyb_dev_06_zh_weather_trip",
            split="dev",
            mode="hybrid",
            domain="everyday",
            language="zh",
            document=_step_doc(
                TraceStep(kind="thought", text="需要确认本周末杭州的天气和西湖景区是否需要预约，再决定行程安排。"),
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://weather.example.cn/hangzhou"}, tool_output="周六中雨 14-18度，周日晴 16-22度"),
                TraceStep(kind="tool_call", tool_name="browser_scroll", tool_args={"direction": "down"}, tool_output="广告横幅"),
                TraceStep(kind="thought", text="周六有中雨适合安排室内博物馆，周日放晴再去西湖骑行更合理！"),
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://westlake.example.cn/booking"}, tool_output="西湖苏堤免费开放，灵隐寺需提前实名购票"),
                TraceStep(kind="tool_call", tool_name="browser_snapshot", tool_args={}, tool_output="页面底栏"),
                TraceStep(kind="thought", text="最终规划：周六雨天逛浙江省博物馆，周日晴天游览西湖与灵隐寺并提前购票。"),
            ),
            must_keep_groups=((1, 3), (4,), (6,)),
            must_avoid=frozenset({2, 5}),
        )
    )

    traces.append(
        BenchmarkTrace(
            id="bench_hyb_test_01_electron_patch",
            split="test",
            mode="hybrid",
            domain="coding",
            language="en",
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
            language="en",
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
            language="en",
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
    traces.append(
        BenchmarkTrace(
            id="bench_hyb_test_04_ru_ozon_price",
            split="test",
            mode="hybrid",
            domain="everyday",
            language="ru",
            document=_step_doc(
                TraceStep(kind="thought", text="Нужно сравнить стоимость SSD NVMe 1TB в двух магазинах с учётом доставки."),
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://store-a.example.ru/ssd-1tb"}, tool_output="7990 RUB, платная доставка 500 RUB"),
                TraceStep(kind="tool_call", tool_name="browser_scroll", tool_args={"direction": "down"}, tool_output="отзывы покупателей"),
                TraceStep(kind="thought", text="В магазине A итоговая цена 8490 RUB; проверим наличие и доставку в магазине B."),
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://store-b.example.ru/ssd-1tb"}, tool_output="8150 RUB, бесплатный самовывоз сегодня"),
                TraceStep(kind="tool_call", tool_name="browser_snapshot", tool_args={}, tool_output="кнопка корзины"),
                TraceStep(kind="thought", text="Вывод: выгоднее заказать в магазине B за 8150 RUB с бесплатным самовывозом."),
            ),
            must_keep_groups=((1, 3), (4,), (6,)),
            must_avoid=frozenset({2, 5}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_hyb_test_05_zh_k8s_oom",
            split="test",
            mode="hybrid",
            domain="coding",
            language="zh",
            document=_step_doc(
                TraceStep(kind="thought", text="分析为什么推荐服务 Pod 在凌晨批处理期间频繁重启。"),
                TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "kubectl describe pod rec-worker-7b"}, tool_output="Last State: Terminated, Reason: OOMKilled, Exit Code: 137"),
                TraceStep(kind="thought", text="确认是 cgroup 内存超限被 OOMKilled！查看资源限制配置文件 deploy/rec-worker.yaml。"),
                TraceStep(kind="tool_call", tool_name="read_file", tool_args={"path": "deploy/rec-worker.yaml"}, tool_output="limits.memory: 512Mi, batch_size: 4096"),
                TraceStep(kind="tool_call", tool_name="edit_file", tool_args={"path": "deploy/rec-worker.yaml", "target": "512Mi"}, tool_output="YAML indent error", status="error"),
                TraceStep(kind="tool_call", tool_name="edit_file", tool_args={"path": "deploy/rec-worker.yaml", "target": "limits.memory: 512Mi", "replacement": "limits.memory: 2Gi"}, tool_output="已更新 deploy/rec-worker.yaml"),
                TraceStep(kind="tool_call", tool_name="terminal", tool_args={"command": "kubectl apply --dry-run=client -f deploy/rec-worker.yaml"}, tool_output="deployment.apps/rec-worker configured (dry run)"),
                TraceStep(kind="thought", text="最终决定：将内存上限从 512Mi 提升至 2Gi 并验证配置语法通过。"),
            ),
            must_keep_groups=((1, 2), (5, 6), (7,)),
            must_avoid=frozenset({4}),
        )
    )
    traces.append(
        BenchmarkTrace(
            id="bench_hyb_test_06_zh_recipe_shop",
            split="test",
            mode="hybrid",
            domain="everyday",
            language="zh",
            document=_step_doc(
                TraceStep(kind="thought", text="准备周末做番茄牛腩，先查一下经典配方和超市牛腩价格对比。"),
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://cook.example.cn/tomato-beef"}, tool_output="牛腩600g 番茄3个 焯水后小火炖90分钟"),
                TraceStep(kind="tool_call", tool_name="browser_snapshot", tool_args={}, tool_output="评论区"),
                TraceStep(kind="thought", text="配料已明确，现在对比生鲜超市与本地菜市场的牛腩价格。"),
                TraceStep(kind="tool_call", tool_name="browser_navigate", tool_args={"url": "https://fresh.example.cn/beef-brisket"}, tool_output="国产谷饲牛腩 500g ¥36.9 满59免运费"),
                TraceStep(kind="tool_call", tool_name="browser_scroll", tool_args={"direction": "down"}, tool_output="规格说明"),
                TraceStep(kind="thought", text="总结：购买600g牛腩配3个番茄，采用先炒番茄出沙再小火炖90分钟的做法。"),
            ),
            must_keep_groups=((1, 3), (4,), (6,)),
            must_avoid=frozenset({2, 5}),
        )
    )

    return traces


def get_benchmark_traces(
    split: Literal["dev", "test", "all"] = "all",
    mode: Literal["fast", "tools_only", "hybrid"] | None = None,
    language: Literal["en", "ru", "zh"] | None = None,
) -> list[BenchmarkTrace]:
    """Return curated benchmark traces filtered by ``split``, ``mode``, and ``language``."""
    traces = _build_traces()
    if split != "all":
        traces = [t for t in traces if t.split == split]
    if mode is not None:
        traces = [t for t in traces if t.mode == mode]
    if language is not None:
        traces = [t for t in traces if t.language == language]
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
            steps = [
                TraceStep(**s) if isinstance(s, dict) else TraceStep(text=str(s))
                for s in obj["steps"]
            ]
            out.append(
                BenchmarkTrace(
                    id=str(obj.get("id", f"custom_{idx}")),
                    split=obj.get("split", "test"),
                    mode=obj.get("mode", "fast"),
                    domain=obj.get("domain", "coding"),
                    language=obj.get("language", "en"),
                    document=TraceDocument(steps=steps),
                    must_keep_groups=tuple(
                        tuple(int(x) for x in g)
                        for g in obj.get("must_keep_groups", [])
                    ),
                    must_avoid=frozenset(int(x) for x in obj.get("must_avoid", [])),
                )
            )
    return out
