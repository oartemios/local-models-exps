"""Последовательный цикл Runtime W2: бюджеты, маршрут, верификация, состояние.

Правила W2 (architecture.md §4.6, §4.9, §5):

- план проверяется StaticPlanner до создания состояния;
- весь цикл идёт под lease задачи; commit и запись журнала выполняются только
  через lease (`lease.commit`, `lease.record_attempt`) с проверкой владения;
- бюджеты W2: абсолютный monotonic deadline задачи и `max_calls` (вызовы
  исполнителей всех способов); срок операции — минимум границ задачи и
  операции на той же шкале внедрённых часов; локальное истечение срока начатой
  операции — её отказ `deadline_exceeded`, а не остановка задачи (пока жив
  общий бюджет);
- коды ошибок терминальных непринятых операций фиксируются в снимке
  (`op_errors`), включая `dependency_not_accepted` для `blocked` при
  терминализации;
- после захвата lease снимок перечитывается (`lease.state()`) и обязан быть
  pristine (ревизия 1, running, все pending, calls_used 0, без result/error/
  op_errors); pristine включает журнал: под lease он обязан быть пустым и
  целостным; иначе `StateError("task_not_pristine")` до любых вызовов
  исполнителя и записей журнала;
- отказы до вызова исполнителя (`InputError` кроме fatal, `RouteError`,
  отсутствие исполнителя или верификатора) проверяют бюджет задачи: при
  исчерпании операция остаётся pending и терминализируется без записи
  попытки; fatal `source_pending`/`invalid_outcome` — всегда fail-closed;
- после верификатора локальный срок `op_deadline` проверяется для всех
  веток (accepted/rejected/invalid_verdict/verifier_exception);
- предохранитель `pre_replace_guard` передаётся во ВСЕ per-op commit:
  для исходов до вызова исполнителя (blocked/failed InputError, RouteError,
  отсутствие исполнителя/верификатора, локальный срок до вызова) guard
  проверяет общий бюджет задачи (now >= task_deadline или calls_used >=
  max_calls); его отказ оставляет операцию pending, останавливает цикл и
  терминализирует её (skipped/blocked) без записи попытки; для исходов
  после вызова (failed, rejected, accepted) guard проверяет срок операции
  (now >= op_deadline); его отказ отменяет commit, после чего выполняется
  заменяющий commit failed deadline_exceeded БЕЗ guard и ровно одна запись
  попытки deadline_exceeded (calls=1, маршрут, executor_version);
  терминализационный и finish commit идут без guard;
- порядок публикации: AcceptedOutput строится под владением до commit и
  виден только после успешной фиксации; ошибка сериализации от любого
  commit даёт одну error-запись `serialization_failed` и не меняет снимок;
- единственная финализация попытки: per-op флаг ставится после успешного
  commit до вызова журнала; сбой журнала/построения записи после commit
  пробрасывается как есть без повторной записи и без error-записи поверх
  accepted; skipped записей не получают; сначала commit состояния, затем
  record_attempt;
- fail-closed при `source_pending`, `invalid_outcome`, `execution_mismatch`;
  неожиданный `ContractError` даёт error-запись с его кодом; неожиданный
  `StateError` до финализации — error-запись с его кодом; иное неожиданное
  исключение до финализации даёт error-запись `internal_error` и
  `ContractError("internal_error")`; после финализации исходное исключение
  пробрасывается без маскировки; сбой самой error-записи не маскирует
  первичный отказ (наружу — исходное исключение или `internal_error`);
- результат router проверяется на тип `RouteDecision` до чтения полей;
  не-RouteDecision — `internal_error` с route=None без чтения полей.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Protocol

from .contracts import (
    ContractError,
    ExecutionEnv,
    ExecutionResult,
    Executor,
    InputError,
    OpOutcome,
    Operation,
    PreparedInput,
    RouteDecision,
    StateView,
    TaskResult,
    TaskSpec,
    Verdict,
    Verifier,
)
from .planner import StaticPlanner
from .refs import accept_output, build_task_result, resolve_inputs
from .router import RouteError
from .state import ExecutionScope, StateChanges, StateError, StateStore
from .telemetry import AttemptRecord

_BLOCKED_INPUT_CODES = frozenset(
    {"source_rejected", "source_failed", "source_blocked", "source_skipped"}
)
_FATAL_INPUT_CODES = frozenset({"source_pending", "invalid_outcome"})
_DEPENDENCY_FAILED_STATUSES = frozenset(
    {"rejected", "failed", "blocked", "skipped"}
)


def _state_is_pristine(state) -> bool:
    """Снимок пригоден для нового прогона: только что создан и нетронут."""
    return (
        state.revision == 1
        and state.status == "running"
        and state.calls_used == 0
        and state.result is None
        and state.error is None
        and len(state.op_errors) == 0
        and all(
            outcome.status == "pending" for outcome in state.ops.values()
        )
    )


class Clock(Protocol):
    """Внедряемые монотонные часы runtime."""

    def monotonic_ns(self) -> int:
        ...


class SystemClock:
    """Часы по умолчанию на основе time.monotonic_ns."""

    def monotonic_ns(self) -> int:
        return time.monotonic_ns()


class _Router(Protocol):
    def route(self, operation: Operation, state: StateView) -> RouteDecision:
        ...


class Runtime:
    """Последовательный цикл исполнения задач W2."""

    def __init__(
        self,
        store: StateStore,
        scope: ExecutionScope,
        router: _Router,
        executors: Mapping[str, Executor],
        verifiers: Mapping[str, Verifier],
        clock: Clock | None = None,
    ) -> None:
        self._store = store
        self._scope = scope
        self._router = router
        self._executors = executors
        self._verifiers = verifiers
        self._clock: Clock = SystemClock() if clock is None else clock

    def run(self, task: TaskSpec) -> TaskResult:
        # Шаг 1: план проверяется до создания состояния.
        plan = StaticPlanner().plan(task)
        # Шаг 2: состояние создаётся один раз; StateError (task_exists и др.)
        # пробрасывается.
        self._store.create(self._scope, task)
        # Шаг 3: бюджеты задачи на шкале внедрённых часов.
        task_deadline = self._clock.monotonic_ns() + task.limits.deadline_ns
        calls_used = 0
        # Шаг 4: весь цикл под владением задачей.
        with self._store.lease(self._scope, task.task_id) as lease:
            # Шаг 4a: перечитывание под lease; не-pristine отклоняется
            # fail-closed до вызовов и записей журнала.
            state = lease.state()
            if not _state_is_pristine(state):
                raise StateError("task_not_pristine")
            # Pristine включает журнал: под lease до обработки операций
            # журнал обязан быть пустым и целостным (journal-only handoff).
            try:
                existing_attempts = self._store.attempts(
                    self._scope, task.task_id
                )
            except StateError:
                raise StateError("task_not_pristine") from None
            if existing_attempts:
                raise StateError("task_not_pristine")

            def task_budget_exhausted():
                return (
                    self._clock.monotonic_ns() >= task_deadline
                    or calls_used >= task.limits.max_calls
                )

            stopped = False
            for operation in plan.task.operations:
                if stopped:
                    break
                # Шаг b: бюджет задачи проверяется до начала обработки.
                now = self._clock.monotonic_ns()
                if task_budget_exhausted():
                    stopped = True
                    break
                started_ns = now
                op_id = operation.op_id
                outcomes = state.ops
                route: RouteDecision | None = None
                calls_made = 0
                attempt_version: str | None = None
                finalized = False

                def record_error(code):
                    nonlocal finalized
                    finalized = True
                    # Сбой вторичной error-записи не маскирует первичный
                    # отказ: вызывающий код пробрасывает первичный сразу.
                    try:
                        self._record_attempt(
                            lease,
                            task,
                            op_id,
                            status="error",
                            started_ns=started_ns,
                            calls=calls_made,
                            route=route,
                            executor_version=attempt_version,
                            error=code,
                        )
                    except Exception:
                        pass

                def commit_pre_call(changes):
                    """Per-op commit до вызова: guard общего бюджета задачи.

                    Отказ guard отменяет замену; операция остаётся pending,
                    запись попытки не делается (вызывающий делает break).
                    """
                    nonlocal state, finalized

                    def guard():
                        if task_budget_exhausted():
                            raise ContractError("deadline_exceeded")

                    try:
                        state = lease.commit(
                            state.revision,
                            changes,
                            pre_replace_guard=guard,
                        )
                    except ContractError as exc:
                        if exc.code != "deadline_exceeded":
                            raise
                        return False
                    finalized = True
                    return True

                def replace_deadline(executor_version):
                    """Заменяющий commit failed deadline_exceeded без guard."""
                    nonlocal state, finalized
                    state = lease.commit(
                        state.revision,
                        StateChanges(
                            ops={op_id: OpOutcome("failed")},
                            op_errors={op_id: "deadline_exceeded"},
                            calls_used=calls_used,
                        ),
                    )
                    finalized = True
                    self._record_attempt(
                        lease,
                        task,
                        op_id,
                        status="failed",
                        started_ns=started_ns,
                        calls=1,
                        route=route,
                        executor_version=executor_version,
                        error="deadline_exceeded",
                    )

                def commit_post_call(
                    changes, *, status, error=None, executor_version=None
                ):
                    """Per-op commit после вызова: guard срока операции.

                    Отказ guard отменяет commit и даёт заменяющую фиксацию
                    failed deadline_exceeded без guard с одной записью.
                    """
                    nonlocal state, finalized

                    def guard():
                        if self._clock.monotonic_ns() >= op_deadline:
                            raise ContractError("deadline_exceeded")

                    try:
                        state = lease.commit(
                            state.revision,
                            changes,
                            pre_replace_guard=guard,
                        )
                    except ContractError as exc:
                        if exc.code != "deadline_exceeded":
                            raise
                        replace_deadline(executor_version)
                        return False
                    finalized = True
                    self._record_attempt(
                        lease,
                        task,
                        op_id,
                        status=status,
                        started_ns=started_ns,
                        calls=1,
                        route=route,
                        executor_version=executor_version,
                        error=error,
                    )
                    return True

                try:
                    # Шаг c: разрешение входов по снимку исходов.
                    try:
                        resolved = resolve_inputs(plan, op_id, outcomes)
                    except InputError as exc:
                        if exc.code in _FATAL_INPUT_CODES:
                            # Нарушение целостности: fail-closed независимо
                            # от бюджета, состояние остаётся running, прогон
                            # неполный.
                            record_error(exc.code)
                            raise ContractError(exc.code)
                        if task_budget_exhausted():
                            # Общий бюджет исчерпан: операция неначатая,
                            # остаётся pending и терминализируется без
                            # записи попытки.
                            stopped = True
                            break
                        if exc.code in _BLOCKED_INPUT_CODES:
                            if not commit_pre_call(
                                StateChanges(
                                    ops={op_id: OpOutcome("blocked")},
                                    op_errors={op_id: exc.code},
                                    calls_used=calls_used,
                                )
                            ):
                                stopped = True
                                break
                            self._record_attempt(
                                lease,
                                task,
                                op_id,
                                status="blocked",
                                started_ns=started_ns,
                                calls=0,
                                error=exc.code,
                            )
                            continue
                        if not commit_pre_call(
                            StateChanges(
                                ops={op_id: OpOutcome("failed")},
                                op_errors={op_id: exc.code},
                                calls_used=calls_used,
                            )
                        ):
                            stopped = True
                            break
                        self._record_attempt(
                            lease,
                            task,
                            op_id,
                            status="failed",
                            started_ns=started_ns,
                            calls=0,
                            error=exc.code,
                        )
                        continue
                    # Шаг d: маршрутизация.
                    try:
                        decision = self._router.route(
                            operation,
                            StateView(
                                task_id=task.task_id,
                                revision=state.revision,
                            ),
                        )
                    except RouteError as exc:
                        if task_budget_exhausted():
                            # Операция остаётся pending и терминализируется.
                            stopped = True
                            break
                        if not commit_pre_call(
                            StateChanges(
                                ops={op_id: OpOutcome("failed")},
                                op_errors={op_id: exc.code},
                                calls_used=calls_used,
                            )
                        ):
                            stopped = True
                            break
                        self._record_attempt(
                            lease,
                            task,
                            op_id,
                            status="failed",
                            started_ns=started_ns,
                            calls=0,
                            error=exc.code,
                        )
                        continue
                    # Решение маршрута проверяется на тип до чтения полей.
                    if not isinstance(decision, RouteDecision):
                        record_error("internal_error")
                        raise ContractError("internal_error")
                    route = decision
                    # Шаг e: способ исполнения решения обязан совпадать
                    # с планом.
                    if route.executor_kind != operation.execution:
                        record_error("execution_mismatch")
                        raise ContractError("execution_mismatch")
                    # Шаг f: наличие исполнителя и верификатора.
                    executor = self._executors.get(route.executor_ref)
                    if executor is None:
                        if task_budget_exhausted():
                            stopped = True
                            break
                        if not commit_pre_call(
                            StateChanges(
                                ops={op_id: OpOutcome("failed")},
                                op_errors={op_id: "unavailable"},
                                calls_used=calls_used,
                            )
                        ):
                            stopped = True
                            break
                        self._record_attempt(
                            lease,
                            task,
                            op_id,
                            status="failed",
                            started_ns=started_ns,
                            calls=0,
                            route=route,
                            error="unavailable",
                        )
                        continue
                    verifier = self._verifiers.get(operation.verifier_id)
                    if verifier is None:
                        if task_budget_exhausted():
                            stopped = True
                            break
                        if not commit_pre_call(
                            StateChanges(
                                ops={op_id: OpOutcome("failed")},
                                op_errors={op_id: "unknown_verifier"},
                                calls_used=calls_used,
                            )
                        ):
                            stopped = True
                            break
                        self._record_attempt(
                            lease,
                            task,
                            op_id,
                            status="failed",
                            started_ns=started_ns,
                            calls=0,
                            route=route,
                            error="unknown_verifier",
                        )
                        continue
                    # Шаг g: бюджет задачи и локальный срок операции перед
                    # вызовом исполнителя.
                    op_deadline = min(
                        task_deadline,
                        started_ns + operation.limits.deadline_ns,
                    )
                    now = self._clock.monotonic_ns()
                    if (
                        now >= task_deadline
                        or calls_used >= task.limits.max_calls
                    ):
                        # Операция остаётся pending и терминализируется
                        # шагом 6.
                        stopped = True
                        break
                    if now >= op_deadline:
                        if not commit_pre_call(
                            StateChanges(
                                ops={op_id: OpOutcome("failed")},
                                op_errors={op_id: "deadline_exceeded"},
                                calls_used=calls_used,
                            )
                        ):
                            stopped = True
                            break
                        self._record_attempt(
                            lease,
                            task,
                            op_id,
                            status="failed",
                            started_ns=started_ns,
                            calls=0,
                            route=route,
                            error="deadline_exceeded",
                        )
                        continue
                    # Шаг h: вызов исполнителя.
                    prepared = PreparedInput(resolved=resolved)
                    env = ExecutionEnv(
                        workspace_ref=task.workspace_ref,
                        deadline_ns=op_deadline,
                    )
                    executor_raised = False
                    try:
                        candidate = executor.execute(
                            operation, prepared, env
                        )
                    except Exception:
                        calls_used += 1
                        calls_made = 1
                        executor_raised = True
                        candidate = ExecutionResult(
                            status="error",
                            value=None,
                            executor_version="unknown",
                            error="executor_exception",
                        )
                    else:
                        calls_used += 1
                        calls_made = 1
                    candidate_version = (
                        candidate.executor_version
                        if isinstance(candidate, ExecutionResult)
                        else None
                    )
                    attempt_version = candidate_version
                    # Шаг i: срок операции после вызова; кандидат
                    # отбрасывается, верификация не вызывается. Срок уже
                    # истёк (часы монотонны), поэтому guard заведомо
                    # сработал бы: сразу заменяющий commit без guard.
                    if self._clock.monotonic_ns() >= op_deadline:
                        replace_deadline(candidate_version)
                        continue
                    # Шаг j: форма и статус кандидата.
                    if not isinstance(candidate, ExecutionResult):
                        commit_post_call(
                            StateChanges(
                                ops={op_id: OpOutcome("failed")},
                                op_errors={op_id: "invalid_candidate"},
                                calls_used=calls_used,
                            ),
                            status="failed",
                            error="invalid_candidate",
                            executor_version=candidate_version,
                        )
                        continue
                    if candidate.status != "completed":
                        error = (
                            "executor_exception"
                            if executor_raised
                            else "executor_" + candidate.status
                        )
                        commit_post_call(
                            StateChanges(
                                ops={op_id: OpOutcome("failed")},
                                op_errors={op_id: error},
                                calls_used=calls_used,
                            ),
                            status="failed",
                            error=error,
                            executor_version=candidate.executor_version,
                        )
                        continue
                    # Шаг k: верификация кандидата.
                    verifier_error = None
                    try:
                        verdict = verifier.verify(
                            operation,
                            candidate,
                            StateView(
                                task_id=task.task_id,
                                revision=state.revision,
                            ),
                        )
                    except Exception:
                        verifier_error = "verifier_exception"
                    if verifier_error is None and not isinstance(
                        verdict, Verdict
                    ):
                        verifier_error = "invalid_verdict"
                    # Локальный срок после верификации для всех веток.
                    if self._clock.monotonic_ns() >= op_deadline:
                        commit_post_call(
                            StateChanges(
                                ops={op_id: OpOutcome("failed")},
                                op_errors={op_id: "deadline_exceeded"},
                                calls_used=calls_used,
                            ),
                            status="failed",
                            error="deadline_exceeded",
                            executor_version=candidate.executor_version,
                        )
                        continue
                    if verifier_error is not None:
                        commit_post_call(
                            StateChanges(
                                ops={op_id: OpOutcome("failed")},
                                op_errors={op_id: verifier_error},
                                calls_used=calls_used,
                            ),
                            status="failed",
                            error=verifier_error,
                            executor_version=candidate.executor_version,
                        )
                        continue
                    # Шаг l: отказ верификатора.
                    if not verdict.accepted:
                        commit_post_call(
                            StateChanges(
                                ops={op_id: OpOutcome("rejected")},
                                calls_used=calls_used,
                            ),
                            status="rejected",
                            executor_version=candidate.executor_version,
                        )
                        continue
                    # Шаг m: порядок публикации W2 п.5 — всё способное
                    # ошибиться до commit, публикация после успешной фиксации.
                    future_revision = state.revision + 1
                    output = accept_output(
                        task.task_id,
                        op_id,
                        future_revision,
                        candidate,
                        verdict,
                    )
                    changes = StateChanges(
                        ops={op_id: OpOutcome("accepted", output)},
                        calls_used=calls_used,
                    )
                    commit_post_call(
                        changes,
                        status="accepted",
                        executor_version=candidate.executor_version,
                    )
                except ContractError as exc:
                    if exc.code == "serialization_failed":
                        if not finalized:
                            record_error("serialization_failed")
                        raise
                    if finalized:
                        raise
                    record_error(exc.code)
                    raise
                except StateError as exc:
                    if finalized:
                        raise
                    record_error(exc.code)
                    raise
                except Exception:
                    if finalized:
                        raise
                    record_error("internal_error")
                    raise ContractError("internal_error") from None
            # Шаг 6: терминализация неначатых операций при остановке.
            # Учитываются уже staged обновления в порядке плана.
            if stopped:
                updates = {}
                error_codes = {}
                effective = {}
                for operation in plan.task.operations:
                    op_id = operation.op_id
                    if state.ops[op_id].status != "pending":
                        effective[op_id] = state.ops[op_id].status
                        continue
                    dependency_failed = any(
                        effective.get(
                            dependency, state.ops[dependency].status
                        )
                        in _DEPENDENCY_FAILED_STATUSES
                        for dependency in operation.depends_on
                    )
                    if dependency_failed:
                        updates[op_id] = OpOutcome("blocked")
                        error_codes[op_id] = "dependency_not_accepted"
                        effective[op_id] = "blocked"
                    else:
                        updates[op_id] = OpOutcome("skipped")
                        effective[op_id] = "skipped"
                if updates:
                    state = lease.commit(
                        state.revision,
                        StateChanges(
                            ops=updates,
                            op_errors=error_codes,
                            calls_used=calls_used,
                        ),
                    )
            # Шаг 7: единственный итог на полной терминальной карте.
            result = build_task_result(plan, state.ops)
            lease.commit(
                state.revision,
                StateChanges(calls_used=calls_used, finish=result),
            )
        return result

    def _record_attempt(
        self,
        lease,
        task: TaskSpec,
        op_id: str,
        *,
        status: str,
        started_ns: int,
        calls: int,
        route: RouteDecision | None = None,
        executor_version: str | None = None,
        error: str | None = None,
    ) -> None:
        """Записать единственную терминальную запись попытки (attempt=1)."""
        record = AttemptRecord(
            run_id=self._scope.run_id,
            variant=self._scope.variant,
            block_id=self._scope.block_id,
            task_id=task.task_id,
            op_id=op_id,
            attempt=1,
            status=status,
            started_ns=started_ns,
            finished_ns=self._clock.monotonic_ns(),
            calls=calls,
            route_id=route.policy_id if route is not None else None,
            executor_ref=route.executor_ref if route is not None else None,
            backend_ref=route.backend_ref if route is not None else None,
            route_reason=route.reason if route is not None else None,
            device=None,
            executor_version=executor_version,
            error=error,
        )
        lease.record_attempt(record)


__all__ = ["Clock", "SystemClock", "Runtime"]
