# trace-compressor

Локальная модульная Python-библиотека для сжатия длинных трейсов рассуждений LLM (Chain-of-Thought) в ключевые **Decision Points** без вызова больших LLM и без жестких словарей ключевых слов.

## Архитектура

- **Public API (`types.py`)**: `TraceStep`, `TraceDocument`, `DecisionPoint`, `CompressionResult` (экспорт в `.to_markdown()`, `.to_dict()`, `.to_json()`).
- **Shared Context (`context.py`)**: `TraceContext` с ленивым кэшированием `get_or_compute(key, fn)` — эмбеддинги и структурные признаки вычисляются не более одного раза на документ.
- **Scorers (`scorers/`)**:
  - `SemanticBoundaryScorer` — скользящее окно TextTiling поверх компактных эмбеддингов (`cointegrated/rubert-tiny2` / `intfloat/multilingual-e5-small`).
  - `GraphCentralityScorer` — LexRank/TextRank центральность на графе косинусного сходства (переиспользует кэш эмбеддингов).
  - `NLIDecisionScorer` — опциональная zero-shot NLI оценка (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`).
  - `StructuralShiftScorer` — бессловарное отслеживание перехода от длинных вопросительных/неопределенных шагов к коротким утвердительным фиксациям.
  - `PhaseTransitionScorer` — переходы между фазами работы агента (`explore` → `mutate` → `verify`).
  - `DataFlowScorer` — причинно-следственные связи по данным (`tool_output` → последующие `tool_args`).
  - `LoopAndPivotScorer` — схлопывание повторяющихся серий вызовов и фиксация разворотов после ошибок (`status == "error"`).
- **Пресеты (`config.yaml`)**: `fast`, `accurate`, `tools_only`, `hybrid`.
- **Pipeline (`pipeline.py`)**: `DecisionPipeline` (нормализация `minmax`/`zscore`, взвешенное суммирование, выбор локальных пиков через `scipy.signal.find_peaks`) и фасад `TraceCompressor`.

## Установка

```bash
pip install -e ".[dev]"
# С поддержкой NLI-модуля:
pip install -e ".[nli,dev]"
```

## Использование

```python
from trace_compressor import (
    TraceCompressor,
    SemanticBoundaryScorer,
    GraphCentralityScorer,
    StructuralShiftScorer,
)

# 1. Через код
compressor = TraceCompressor(
    scorers=[
        (SemanticBoundaryScorer(), 0.5),
        (GraphCentralityScorer(), 0.3),
        (StructuralShiftScorer(), 0.2),
    ],
    peak_distance=2,
    min_score=0.55,
)

# 2. Через YAML-конфиг
compressor = TraceCompressor.from_config("config.yaml", preset="fast")

result = compressor.compress(raw_trace_text)
print(result.to_markdown(include_breakdown=True))
```

## Расширение новыми модулями

Любой внешний подход (Chonkie, wtpsplit/SaT, Sumy, IsaNLP RST) можно обернуть в подкласс `BaseScorer`:

```python
import numpy as np
from trace_compressor import BaseScorer, TraceContext, register_scorer

@register_scorer
class CustomRSTNucleusScorer(BaseScorer):
    name = "rst_nucleus"

    def score(self, ctx: TraceContext) -> np.ndarray:
        return np.zeros(ctx.num_steps, dtype=np.float64)
```
