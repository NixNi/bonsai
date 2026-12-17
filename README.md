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
  - `OutputNoveltyScorer` — информационный прирост от `tool_output` (новые сущности и идентификаторы без обязательных исходящих вызовов).
  - `LoopAndPivotScorer` — схлопывание повторяющихся серий вызовов и фиксация разворотов после ошибок (`status == "error"`).
- **Пресеты (`config.yaml`)**: `fast`, `accurate`, `tools_only`, `hybrid`, `code`, `hybrid_accurate`.
- **Pipeline (`pipeline.py`)**: `DecisionPipeline` (нормализация `minmax`/`zscore`, взвешенное суммирование, выбор локальных пиков через `scipy.signal.find_peaks`, семантическая дедупликация с защитой `url`/`path`/`ref`, адаптивный бюджет) и фасад `TraceCompressor`.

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

## Работа в закрытом контуре (Offline / Local Weights)

Для сред без доступа к HuggingFace Hub веса можно заранее сохранить на диск в переносимом формате:

```bash
# 1. На машине с интернетом — скачать веса нужных пресетов в каталог ./local_models
trace-compressor-models download --config config.yaml --output ./local_models --presets fast tools_only hybrid

# Проверить наличие моделей локально
trace-compressor-models list --config config.yaml --models-dir ./local_models
```

```python
# 2. В закрытом контуре — загрузка строго с диска без сетевых запросов
compressor = TraceCompressor.from_config(
    "config.yaml",
    preset="hybrid",
    models_dir="./local_models",
    local_files_only=True,
)
```

Также поддерживаются переменные окружения `TRACE_COMPRESSOR_MODELS_DIR=./local_models` и `TRACE_COMPRESSOR_OFFLINE=1` (а также стандартный `HF_HUB_OFFLINE=1`).

## Бенчмарк и калибровка весов (`benchmarks/`)

```bash
# Оценка пресетов на встроенном dev/test наборе (работает полностью оффлайн)
python -m benchmarks.evaluate --config config.yaml --split all --offline

# Быстрый локальный подбор весов и порогов на dev с проверкой на отложенном test
python -m benchmarks.tune --config config.yaml --preset tools_only --trials 40 --seed 42 --offline
```
