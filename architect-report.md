# W1 — уточнения публичных контрактов для лидера

Предложение, не изменение норм opbench. Python 3.10+, stdlib. Ниже frozen dataclasses с именованными аргументами; без `=` поле обязательно, `{}` означает отдельную пустую карту. J — глубоко фиксированное JSON-значение, Obj = Mapping[str,J]. Статусы и перечисления — закрытые строковые Literal с проверкой при исполнении, не только аннотации.

## 1. Три решения

### 1.1. Источник итогового кандидата

- `OutputRef(op_id:str, pointer:str)`; единая запись на проводе `{"$ref":{"op_id":"…","pointer":""}}`. Оба ключа обязательны; лишние запрещены.
- `TaskSpec(schema_version:int, task_id:str, goal:str, operations:tuple[Operation,...], workspace_ref:str, limits:Limits, result_ref:OutputRef, metadata:Obj={})`. Обязательный result_ref указывает на любую объявленную операцию этой задачи. Это не ребро DAG. Нет неявного «последнего результата».
- `ExecutionPlan(task:TaskSpec)` — проверенный неизменяемый снимок; порядок берётся из task.operations, второй копии списка нет.
- `AcceptedOutput(task_id:str, op_id:str, revision:int, value:J)` — проекция опубликованного результата, не второй ExecutionResult. `accept_output(task_id:str, op_id:str, revision:int, candidate:ExecutionResult, verdict:Verdict) -> AcceptedOutput` допустим только при completed и положительном публичном вердикте именно этой попытки, иначе `not_accepted`. Связывает пару вызывающий владелец попытки, не модель. Ревизия — положительный int ревизии задачи при публикации, не номер попытки и не последняя ревизия при чтении. В W1 выдаёт тестовый писатель, в W2 — commit под владением; до успешной фиксации результат не виден.
- `OpStatus = pending | accepted | rejected | failed | blocked | skipped`; только pending нетерминален в W1. rejected — отказ verifier, failed — ошибка входа/исполнения, blocked — зависимость, skipped — не начато при остановке. `OpOutcome(status:OpStatus, output:AcceptedOutput|None=None)`; output присутствует строго при accepted, включая value=null. `Outcomes = Mapping[str,OpOutcome]` по op_id, локально для одной задачи и варианта; проверять тип обёртки и совпадение обоих ID. Нет глобального поиска по op_id.
- `TaskResult(task_id:str, status:TaskStatus, source:OutputRef, revision:int|None, value:J, error:str|None=None)`. `TaskStatus = ready | rejected | blocked | failed | skipped`, все терминальны для проекции; до завершения задачи результата нет. ready означает «кандидат для внешнего checker», не ok. `build_task_result(plan:ExecutionPlan, outcomes:Outcomes) -> TaskResult` — чистая функция после завершения всех ветвей; неполная карта/ pending → `incomplete_task`, чужая запись → `invalid_outcome` (нарушения контракта, не внешний verdict).
- Принятый источник и существующий путь → ready, выбранное значение (включая null), исходная ревизия. Ошибка пути → failed, код ошибки, исходная ревизия. Иначе статус источника переносится, error=`source_` + статус; значение и ревизия null. source всегда задан. Ни подстановки, ни повторного запуска. Ошибка иной ветви не меняет проекцию и не скрывается: отдельно сохраняются исходы всех операций; обязательность проверок для внешней приёмки задаёт потребитель. Недействительный план отклоняется до построения TaskResult; единственный внешний итог отказа оформит адаптер.

### 1.2. Способ исполнения и роль

- `Operation(op_id:str, kind:str, execution:ExecutorKind, inputs:Mapping[str,InputNode], input_types:Mapping[str,TypeSpec], verifier_id:str, limits:Limits, effect:Effect, depends_on:tuple[str,...]=(), input_refs:tuple[ArtifactRef,...]=(), output_schema:Obj|None=None, cacheable:bool=False, retry_policy:RetryPolicy=RetryPolicy())`. InputNode — JSON с разрешённым узлом OutputRef в любой позиции значения; `ArtifactRef(ref:str)` — публичное логическое имя, не полномочие на чтение.
- `ExecutorKind = code | tool | llm`, execution обязательно, без вывода из kind. `Effect = pure | read | write | external`, профиль W1 допускает только pure/read. Проверить непустой verifier_id; не выводить из него способ исполнения. Реестр допустимых действий и проверок нужен до запуска, не часть W1.
- `RouteDecision(executor_kind:ExecutorKind, executor_ref:str, policy_id:str, policy_version:str, reason:str, backend_ref:str|None=None, fallback_ref:str|None=None)`. В конструкторе успешного решения: llm требует непустую логическую роль, иначе строго None; fallback_ref в основном W/X только None. Ошибки `invalid_backend_ref`, `fallback_forbidden`. Решение описывает фактический выбор; W2 на границе маршрута требует executor_kind == operation.execution (`execution_mismatch`), при недоступности — unavailable, не фиктивный маршрут.
- Сначала явный способ из плана, затем **только для llm** таблица роли по kind (W primary; X context/extract fast, остальные primary). `tool/llm` выбирает инструмент, `tool/tool` вызывает доверенный инструмент, `verify/code` модели не требует. Физические привязки только локально. Router в W1 отсутствует.

### 1.3. Типы и ссылки

`input_types` — полная карта **верхних полей потребителя** с тем же набором ключей, что inputs (для пустого входа обе `{}`). Проверять каждое поле после подстановки всех вложенных ссылок, включая литералы. Вложенная форма объекта — не обещание этой карты; если нужен конкретный тип листа, вынести его отдельным входом. Не выводить из output_schema: она необязательна, описывает производителя, не требования потребителя; не нужен интерпретатор JSON Schema.

`TypeSpec = TypeName | tuple[TypeName,...]` (на проводе строка или непустой массив уникальных имён; объединение по ИЛИ). Проверка по точному типу без преобразований:

| Имя | Python до фиксации → после |
|---|---|
| null | None |
| boolean | bool |
| object | dict со строковыми ключами → собственная неизменяемая карта |
| array | list → tuple |
| string | str |
| integer | int, не bool, не 1.0 |
| number | int или конечный float, не bool |

`Origin(source:OutputRef, revision:int)`; `ResolvedInputs(values:Obj, provenance:Mapping[str,Origin])` — ключ provenance есть RFC 6901 pointer места подстановки **в inputs**, не путь в источнике. Два использования источника не затираются.

`resolve_inputs(plan:ExecutionPlan, op_id:str, outcomes:Outcomes) -> ResolvedInputs` берёт операцию из плана, не принимает подменённую. Проверяет готовность **всех** depends_on в порядке объявления, затем обходит поля в порядке Unicode ключей, массивы по индексу. На поле сначала подстановки, затем тип. Подставленное значение — данные, никогда не интерпретировать повторно как `$ref`. Только в исходном дереве inputs ключ `$ref` зарезервирован, форма строго как выше. Schema и результаты не сканировать на ссылки.

`read_pointer(value:J, pointer:str) -> J` общий для обоих путей. Строковая форма RFC 6901: `""` — корень; иначе первый символ `/`, сохранять пустые токены (`/` — пустой ключ), расщепить до декодирования; только `~1` → `/`, затем `~0` → `~`, без повторного декодирования, URI-фрагментов и percent-decoding. Объект — точный ключ без нормализации, включая `-`, `01`. Массив — только ASCII `0|[1-9][0-9]*` с полным совпадением, без `-`, знака, пробелов, ведущих нулей. Слишком длинный индекс сравнить с границей по длине до int. Нет ключа/выход за пределы/спуск через скаляр или null — missing; конечный null есть значение.

| Код InputError | Реакция |
|---|---|
| unknown_operation / not_predecessor / forward_ref / invalid_pointer | дефект плана, обычно уже PlanError; не запускать |
| source_pending | отсутствует или pending; шаг не готов, не выдавать за отказ |
| source_rejected / source_failed / source_blocked / source_skipped | blocked, даже если ребро только порядка |
| invalid_outcome | чужой ID, кандидат вместо принятого, неверная ревизия — нарушение состояния, остановить |
| invalid_index / missing_path / type_mismatch | failed без обращения к исполнителю |

Синтаксис pointer проверяется заранее, индекс — только после определения контейнера. Missing не входит ни в одно объединение. Ошибки несут `code:str, op_id:str|None, path:str` (путь поля), `source:OutputRef|None`; не включать значения/сырой текст в сообщение.

Защита m1: при конструировании всех записей рекурсивно копировать карты в новый приватный dict под MappingProxyType, списки/последовательности в tuple, фиксировать также schema, metadata, input_types, candidate.value и диагностику. Не доверять чужому proxy с изменяемой основой. При разрешении собирать и фиксировать новые контейнеры, разделять только уже собственные неизменяемые поддеревья. Для JSON отдельная обратная проекция в свежие dict/list; не asdict/deepcopy proxy. Циклические Python-контейнеры отклонять.

## 2. StaticPlanner и минимальный API

`Planner.plan(task:TaskSpec) -> ExecutionPlan`; `StaticPlanner` возвращает исходный порядок либо первый `PlanError(code:str, op_id:str|None, path:str)`. Текст — стабильная комбинация этих полей. Порядок фаз ниже; внутри фазы операции в порядке плана, зависимости как объявлены, ключи по Unicode, индексы по возрастанию. Не обходить set для выбора ошибки.

1. Граница декодирования до planner: `invalid_json`, `duplicate_key` на любой глубине (object_pairs_hook), `unsupported_version` (обязательное schema_version строго int 1, не true), `invalid_shape` (пропущенные обязательные/лишние поля, неверные контейнеры), `invalid_ref` (форма). UTF-8, конечные числа, включая проверку переполнения экспоненты, только строковые ключи. Для вывода сортировать ключи, компактные разделители, allow_nan=False. Версия на корне TaskSpec и отдельно сериализуемых конвертах, не на каждом узле. Повторить структурные инварианты для Python-входа; уже потерянные при построении dict дубли не восстановить.
2. `invalid_task` (пустые task_id/goal/workspace_ref), `empty_plan`, `invalid_limits` задачи; индекс всех op_id: `invalid_op_id`, `duplicate_op_id`. Строки-идентификаторы не пустые после strip, не переписывать сами значения.
3. На операцию: `invalid_kind` (пусто, не замыкать расширяемый kind на шесть), `invalid_execution`, `invalid_effect`/`effect_forbidden`, `invalid_verifier`, `invalid_limits`, `invalid_retry`, `input_keys_mismatch`, `invalid_type_spec`, `duplicate_dependency`. Не включать кеш по cacheable.
4. Неизвестные depends_on → `unknown_dependency`; затем входные ссылки → `unknown_operation`, `invalid_pointer`; затем result_ref → `unknown_result_source`, `invalid_pointer`. Не проверять наличие пути по схеме, будущий verdict или позицию результата.
5. DFS по depends_on (включая самопетлю) → `cycle` до проверки порядка; иначе цикл всегда маскировался бы опережением. Затем зависимости на более позднюю операцию → `forward_dependency`.
6. Входные ссылки на себя/позднюю операцию → `forward_ref`, иначе вне прямых depends_on → `not_predecessor`. Транзитивности недостаточно. result_ref от этой фазы освобождён.

`Limits(deadline_ns:int, max_calls:int)` — положительные точные int, длительность в нс от начала соответствующей области, не сохранённое абсолютное время; максимум вызовов исполнителя всех способов в области, не счётчик LLM. W2 вычисляет абсолютный monotonic deadline как минимум границ задачи и операции; токены и инструментальные действия добавить до сравнения. `RetryPolicy(max_attempts:int=1)` — только 1, включая первую попытку.

- `Executor.execute(operation:Operation, prepared:PreparedInput, env:ExecutionEnv) -> ExecutionResult`
- `Verifier.verify(operation:Operation, candidate:ExecutionResult, state:StateView) -> Verdict`
- Минимальные публичные проекции `PreparedInput(resolved:ResolvedInputs)`, `ExecutionEnv(workspace_ref:str, deadline_ns:int)`, `StateView(task_id:str, revision:int)`; в env срок абсолютный. Без доступа к Case, expected или общему состоянию.
- `ExecutionResult(status:ExecutionStatus, value:J, executor_version:str, raw_text:str|None=None, finish_reason:str|None=None, artifacts:tuple[ArtifactRef,...]=(), dependencies:tuple[ArtifactRef,...]=(), usage:Obj|None=None, error:str|None=None)`. Все статусы попытки терминальны: completed/error/timeout/unavailable/cancelled. value обязательно явно, при неуспехе None. error — код. Неизвестные счётчики null, измеренный ноль 0.
- `Verdict(accepted:bool, status:Literal["accepted","rejected"], verifier_version:str, bad_fields:tuple[str,...]=(), diagnostics:tuple[str,...]=(), evidence_refs:tuple[ArtifactRef,...]=(), retryable:bool=False)`; status согласован с accepted, diagnostics — публичные коды. Вердикт не извлекать из ответа модели.

## 3. Граница и проверка

Production W1: `contracts.py` — типы, протоколы, фиксация и строгая JSON-граница; `refs.py` — синтаксис, чтение, разрешение, accept_output и build_task_result; `planner.py` — StaticPlanner, использует синтаксис refs, без обратного импорта; `__init__.py` — экспорт. Без зависимости от opbench.

`harness/tests/`: (1–2) линейный и независимый планы, сохранение порядка и продолжение независимой ветви; (3–6) дубли, цикл/самопетля, неизвестные и опережающие зависимости/ссылки, только транзитивный источник; (7–9) таблица pointer и типов выше, включая `~01`, null/missing, bool/1/1.0, отсутствие вызова; (10–11) результат не последней операции, вложенный путь, ревизия и отказ источника, completed без verifier не проходит; (12) менять исходные вложенные словари, списки, proxy и экспорт после создания и разрешения, проверять неизменность значений и provenance. Дополнительно дубли JSON, версия, отрицательные тесты RouteDecision и стабильность первого кода.

(13) Только тестовый драйвер: прочитать пример, plan → по порядку resolve_inputs → заглушки выбора файла и извлечения, кодовая проверка структуры → независимые публичные verifier-заглушки → accept_output и запись OpOutcome в локальную карту с ростом ревизии → build_task_result. Проверить, что checker получил извлечение, не булев ответ проверки; при отказе find_file обе зависимости blocked, вызовов этих шагов нет. Ни модель, ни настоящий Runtime не нужны.

W2+: цикл, StateStore, защищённый снимок, реестр, router, ModelBackend/HTTP, Telemetry и единственный владелец финала попытки, обрыв журнала/исключение до маршрута, интеграционные проверки отсутствия доступа к закрытым файлам. Не добавлять эти протоколы ради заглушек. W1 не измеряет скорость. Далее W — wall на внешне принятую задачу с ошибками, p95/флаги; X — вызовы/ошибки по ролям только llm; Y — замены по op_id; Z — стоимость индекса и точность источника; AA — формат и компиляция; AB — ложные hit и инвалидирование; AC — регрессии и стоимость на отложенных задачах; AD — сопоставимость условий. Протокол не меняется.

## 4. Точечные правки лидеру

- architecture.md §3 добавить `harness/refs.py | JSON Pointer, разрешение входов, проекции принятых результатов и итога`; §4.1 добавить обязательные поля из §1 и Limits из §2; §4.2 «execution задаёт способ, backend_ref обязателен только для llm и запрещён иначе»; §4.3/4.8 «completed + принятие публичным verifier позволяют опубликовать AcceptedOutput; TaskResult не внешний вердикт».
- §4.5 добавить таблицу типов и правила pointer/фиксации из §1.3; §4.10 «Проверка result_ref не создаёт зависимости; цикл диагностируется раньше опережения», сослаться на порядок §2 выше. §5 перед внешней приёмкой явно собрать TaskResult.
- mvp.md §3 на верхнем уровне добавить:

```json
{"schema_version":1,"result_ref":{"$ref":{"op_id":"extract_instruction","pointer":""}}}
```

В три операции соответственно добавить поля следующих объектов:

```json
[
  {"execution":"llm","input_types":{"question":"string","candidates":"array"}},
  {"execution":"llm","input_types":{"file":"string","fields":"array"}},
  {"execution":"code","input_types":{"candidate":"object"}}
]
```

Пояснить: «check_structure не заменяет поручение своим ответом». experiment-protocol.md §1 заголовок таблицы «Тип операции при execution=llm». decisions.md не менять: уточнения не меняют решений.

## 5. Контрпримеры reviewer

- Если `check_structure` с более новой ревизией меняет источник или ready считается внешним успехом даже при провале обязательной проверки, разделение итогов нарушено.
- Если `context/code` получает fast или `tool/llm` запускает процесс, X меняет не только роль. Если подмена скрытого эталона меняет план/запрос — утечка (opbench/cases.py:17–19 строит schema из expected, не переносить).
- Если результат с ключом `$ref` вызывает второе разыменование, `true` проходит integer, `/01` отвергается на объекте или чужая мутация меняет вход — resolver не сохраняет контракт. Если принимается снимок другого варианта с тем же task_id, W2 нарушил изоляцию: карты не разделять между запусками.

## 6. Открытое

Блокеров W1 нет. До W2 закрепить в адаптере обязательность проверок помимо источника результата; до замеров — численные бюджеты, границы закрытого пакета и остальные проверки живого реестра §7. В W1 не добавлять автоматическое правило «последняя операция — gate».
