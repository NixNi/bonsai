# trace-compressor

Локальная модульная Python-библиотека для сжатия длинных трейсов рассуждений LLM (Chain-of-Thought) в ключевые **Decision Points** без вызова больших LLM и без жестких словарей ключевых слов.

## Архитектура

- **Public API (`types.py`)**: `TraceStep`, `TraceDocument`, `DecisionPoint`, `CompressionResult` (экспорт в `.to_markdown()`, `.to_dict()`, `.to_json()`).
- **Shared Context (`context.py`)**: `TraceContext` с ленивым кэшированием `get_or_compute(key, fn)` — эмбеддинги и структурные признаки вычисляются не более одного раза на документ.
- **Scorers (`scorers/`)**:
  - `SemanticBoundaryScorer` — скользящее окно TextTiling поверх компактных многоязычных эмбеддингов (`intfloat/multilingual-e5-small` для RU/EN/ZH, опционально `cointegrated/rubert-tiny2`).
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

## Выбор моделей по языкам и задачам

Библиотека не привязана к конкретному энкодеру: в большинстве задач достаточно компактной SentenceTransformer-модели (90–470 МБ) и, при необходимости, лёгкого NLI-классификатора. По умолчанию в `config.yaml` используется многоязычный `intfloat/multilingual-e5-small`.

### Рекомендуемые модели по языкам

| Модель | Размер | Языки | `text_prefix` | Калибровка (`dedup` / `graph`) | Когда выбирать |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `intfloat/multilingual-e5-small` *(по умолчанию)* | ~470 МБ | **EN, RU, ZH** + 100 языков | `"passage: "` | `dedup: 0.94–0.95`<br>`graph: 0.78` | Универсальный выбор для смешанных трейсов (`EN+RU+ZH`), кода и tool-use. |
| `cointegrated/rubert-tiny2` | ~118 МБ | Только **RU + EN** *(не для CJK)* | `""` | `dedup: 0.86–0.88`<br>`graph: 0.20` | Максимальная скорость на CPU (~4x быстрее), если в трейсах точно нет иероглифов. **Важно:** китайский/CJK текст превращается в `[UNK]` (ложное сходство ~0.95). |
| `BAAI/bge-small-zh-v1.5` | ~95 МБ | **ZH** (+ базовый EN) | `""` | `dedup: 0.92–0.94`<br>`graph: 0.65–0.75` | Профильная быстрая модель, если поток рассуждений почти целиком на китайском языке. |
| `BAAI/bge-small-en-v1.5` / `sentence-transformers/all-MiniLM-L6-v2` | ~90–133 МБ | Только **EN** (+ код) | `""` | `bge`: `0.92 / 0.70`<br>`MiniLM`: `0.86 / 0.25` | Максимально быстрые и лёгкие энкодеры для чисто англоязычных пайплайнов и tool-логов. |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | ~470 МБ | **EN, RU, ZH**, европейские (50+ языков) | `""` | `dedup: 0.86–0.88`<br>`graph: 0.25–0.35` | Многоязычная альтернатива `e5-small` без префикса и с более широким разбросом косинусных оценок. |
| `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` *(NLI)* | ~560 МБ | **EN, RU, ZH** + 100 языков | — | — | Опциональный `NLIDecisionScorer` в пресетах `accurate` и `hybrid_accurate` для максимальной точности на текстовых выводах. |

### Как выбирать и проверять новую модель

1. **Проверьте покрытие токенизатора на целевом языке.** Главная ловушка компактных моделей — неизвестные символы (`[UNK]`). Быстрая проверка до настройки пайплайна:
   ```python
   from sentence_transformers import SentenceTransformer

   m = SentenceTransformer("intfloat/multilingual-e5-small")
   print(m.tokenizer.tokenize("关键结论：采用随机TTL与互斥锁避免缓存雪崩。"))
   ```
   Если в списке преобладают `[UNK]`, модель не подходит для этого языка.

2. **Подбирайте `text_prefix` строго под семейство модели:**
   - Семейство **E5** (`multilingual-e5-*`, `e5-small-v2`): обязательно задавайте `text_prefix: "passage: "` — шаги трейса являются фрагментами контекста.
   - `rubert-tiny2`, `MiniLM`, `bge-*` (для документов/фрагментов): оставляйте `text_prefix: ""`.

3. **Калибруйте косинусные пороги под распределение сходства модели:**
   - **Анизотропные модели** (`multilingual-e5-*`, `bge-*`) дают плотные эмбеддинги, где даже разные шаги одной задачи имеют косинусное сходство `0.78–0.90`. Старые пороги (`0.86` для дедупликации и `0.20` для графа) начинают склеивать разные решения. Используйте `dedup_similarity_threshold: 0.94`, `tool_dedup_similarity_threshold: 0.95`, `graph_centrality.similarity_threshold: 0.78`.
   - **Изотропные модели** (`rubert-tiny2`, `MiniLM`) дают широкий разброс (`0.35–0.65`) — для них оптимальны `dedup_similarity_threshold: 0.86–0.88` и `graph_centrality.similarity_threshold: 0.20–0.30`.

4. **Держите один и тот же `model_name` и `text_prefix` в `semantic_boundary` и `graph_centrality`:**
   Тогда `TraceContext` вычислит эмбеддинги один раз на документ и переиспользует их между модулями.

5. **Проверяйте на эталонном бенчмарке перед выкладкой:**
   После смены модели или порогов в `config.yaml` прогоните оценку и подбор на своих или встроенных трейсах:
   ```bash
   python -m benchmarks.evaluate --config config.yaml --split all --presets fast tools_only hybrid --offline
   python -m benchmarks.tune --config config.yaml --preset fast --trials 40 --offline
   ```

6. **Переопределение модели в коде (без правки `config.yaml`):**
   ```python
   from trace_compressor import (
       TraceCompressor,
       SemanticBoundaryScorer,
       GraphCentralityScorer,
       StructuralShiftScorer,
   )

   model = "cointegrated/rubert-tiny2"  # или локальный путь ./local_models/bge-small-zh-v1.5
   compressor = TraceCompressor(
       scorers=[
           (SemanticBoundaryScorer(model_name=model, text_prefix=""), 0.5),
           (GraphCentralityScorer(model_name=model, text_prefix="", similarity_threshold=0.20), 0.3),
           (StructuralShiftScorer(), 0.2),
       ],
       dedup_similarity_threshold=0.88,
   )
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

Встроенный корпус включает **36 размеченных трейсов** (**12 на режим**: `fast`, `tools_only`, `hybrid`, с разбивкой `6 dev / 6 test`) на трёх языках (**EN / RU / ZH**). Подробная сводка замеров на 50 реальных трейсах HuggingFace и 36-трейсовом бенчмарке собрана в [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

```bash
# Оценка пресетов на встроенном dev/test наборе (работает полностью оффлайн)
python -m benchmarks.evaluate --config config.yaml --split all --offline

# Фильтр по языку или подключение своего JSONL-набора
python -m benchmarks.evaluate --config config.yaml --language zh --offline

# Быстрый локальный подбор весов и порогов на dev с проверкой на отложенном test
python -m benchmarks.tune --config config.yaml --preset tools_only --trials 40 --seed 42 --offline
```

## Интерактивное веб-демо

Демо вынесено в корневой каталог [`demo/`](demo/) и **не включается** в устанавливаемый wheel-пакет библиотеки `trace-compressor`. Запуск локального веб-интерфейса (на базе `http.server` из стандартной библиотеки, без сторонних фреймворков):

```bash
# Запуск из корня репозитория:
python -m demo

# В закрытом контуре с локальными весами:
python -m demo --offline --models-dir ./local_models
```

В браузере (`http://127.0.0.1:8765`) можно:
- загружать файлы `.txt` / `.md` / `.json` / `.jsonl` или вставлять трейсы вручную (EN / RU / ZH, tool-use и гибридные);
- переключать пресеты (`fast`, `tools_only`, `hybrid`, `code`, `accurate`, `hybrid_accurate`);
- в реальном времени крутить веса скореров, `min_score`, `peak_distance` и `prominence` с пересчётом графика, разбора шагов и экспорта (`.to_markdown()`, `.to_json()`).
