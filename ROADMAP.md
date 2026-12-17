# План развития Bonsai (`trace-compressor`) — Phase 5

Основан на ручной проверке 50 реальных трейсов HuggingFace (`fast`, `tools_only`, `hybrid`) и результатах **Phase 4** (`07a0b35`: дубли `96 → 0`, `[ERR]` в пиках `8 → 0`, оценка качества `18/23/9 → 21/22/7`, на code-задачах `7/13/6 → 11/13/2`).

---

## Блок A — Быстрые победы (регрессии в браузере и потеря финала) — **Выполнен**

> Результат Блока A на 50 трейсах (Baseline → Phase 4 → Блок A): **Хорошо** `18 → 21 → 27 (54%)`, **Плохо** `9 → 7 → 4 (8%)`, реальных дублей `96 → 0 → 0`, `[ERR]` `8 → 0 → 0`, схлопываний `tools_code` `4 → 1 → 0`.

- [x] **A1. Argument-aware / защита целевых аргументов при дедупликации `tool_call`** (`src/trace_compressor/pipeline.py`, `config.yaml`)
  - Реализовано: `tool_dedup_similarity_threshold`, `tool_dedup_min_arg_jaccard` и `protect_distinct_tool_targets` (сохраняет разные `url`/`uri`/`href`/`path`/`file`/`ref`/`selector` одного инструмента, отсекая повторы в `terminal`/`snapshot`/`scroll`).

- [x] **A2. Межмодальная дистанция пиков в `hybrid`** (`src/trace_compressor/pipeline.py`, `config.yaml`)
  - Реализовано: `modality_aware_peaks: true` — поиск пиков и `peak_distance` выполняются отдельно в потоках `thought` и `tool`, сохраняя пары вида «мысль + немедленный `edit`/`submit`/`navigate`».

- [x] **A3. Устранение «слепой зоны» последнего шага $S_{n-1}$** (`src/trace_compressor/scorers/semantic.py`, `src/trace_compressor/scorers/graph.py`, `config.yaml`)
  - Реализовано: масштабируемый `final_step_novelty_weight: 0.85` в `SemanticBoundaryScorer` и `backward_bias` (`1.10` / `1.15`) в `GraphCentralityScorer`.
  - *Наблюдение для Блока B:* на `fast` даже мягкий `backward_bias: 1.10` снизил покрытие со `136 → 115` шагов (`9/7/1 → 7/8/2`), поэтому калибровка `fast` и фильтр мета-планирования (`B1`) вынесены следующим шагом.

---

## Блок B — Усиление качества на `fast` CoT и tool-use без словарей

- [ ] **B1. Безсловарный фильтр мета-планирования через информационную плотность** (`src/trace_compressor/scorers/structural.py`)
  - *Проблема:* в `fast` организационные фразы (*«Let me start by...»*, *«I need to make sure...»*, *«Maybe list in bullet points...»*) перебивают содержательные факты (`fast_day_05`, `fast_day_01`, `fast_code_09`).
  - *Решение:* множитель лексической специфичности без стоп-списков (средний внутритрейсовый IDF токенов + доля длинных/специфичных токенов, чисел, идентификаторов кода и имён собственных), одинаково работающий для RU и EN.

- [ ] **B2. Новый скорер `OutputNoveltyScorer` (информационный прирост от `tool_output`)** (`src/trace_compressor/scorers/`)
  - *Проблема:* `DataFlowScorer` видит только *исходящие* ссылки (`tool_output[i] -> tool_args[j]`), поэтому финальные `read_file` (`tools_code_02` `S23/S24`) и `git show ... diff` (`tools_code_03` `S22`), нужные для финального ответа без нового tool-вызова, получают `0.0`.
  - *Решение:* `OutputNoveltyScorer(BaseScorer)` оценивает прирост новых высоко-IDF токенов/сущностей в `tool_output[i]` относительно уже виденного контекста.

- [ ] **B3. Адаптивный бюджет сжатия (`min_ratio` / `max_ratio` / `max_peaks`)** (`src/trace_compressor/pipeline.py`)
  - *Проблема:* фиксированный `min_score` даёт разную плотность пиков на трейсах длиной 12 и 85 шагов.
  - *Решение:* опциональный `target_ratio` / `max_peaks` с квантильной калибровкой порога для предсказуемого объёма резюме (~15–25% шагов).

---

## Блок C — Энкодеры, пресеты и регрессионный бенчмарк

- [ ] **C1. Пресеты `code` и `hybrid_accurate`** (`config.yaml`)
  - Добавить пресет с более сильным компактным энкодером для кода и URL (`intfloat/multilingual-e5-small` или `BAAI/bge-small-en-v1.5`, ~130 МБ на CPU) и `hybrid_accurate`, подключающий `NLIDecisionScorer` только к `thought`-шагам в паре с tool-скорерами.

- [ ] **C2. Встроенный регрессионный бенчмарк и автотюнинг весов** (`benchmarks/`)
  - Локальный воспроизводимый набор с метриками (`dup_rate`, `err_rate`, `missed_terminal_rate`, `thought/tool balance`, `latency`) на разделённых dev/test-сплитах и скрипт калибровки весов и порогов.
