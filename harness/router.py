"""Минимальный статический router W2.

Политика W: способ исполнения берётся только из `operation.execution` и не
выводится из семантического `kind`. `llm` направляется строго в логическую роль
`primary`, `code`/`tool` — в одноимённый исполнитель без `backend_ref`.
Отсутствие подходящего исполнителя или роли — явный
`RouteError("unavailable", op_id)`, без скрытой замены. Таблица X и выбор роли
по `kind` относятся к этапу X и здесь не реализуются.
"""

from __future__ import annotations

from collections.abc import Iterable

from .contracts import Operation, RouteDecision, StateView


class RouteError(Exception):
    """Типизированный отказ маршрутизации с устойчивым кодом."""

    def __init__(self, code: str, op_id: str | None = None):
        self.code = code
        self.op_id = op_id
        parts = ["route_error", "code=" + str(code)]
        if op_id is not None:
            parts.append("op_id=" + str(op_id))
        super().__init__(" ".join(parts))


class StaticRouter:
    """Статическая политика W: исполнение из operation.execution."""

    def __init__(
        self,
        available_executors: Iterable[str],
        available_backends: Iterable[str],
        policy_id: str = "static-w",
        policy_version: str = "1",
    ):
        self._available_executors = frozenset(available_executors)
        self._available_backends = frozenset(available_backends)
        self._policy_id = policy_id
        self._policy_version = policy_version

    def route(self, operation: Operation, state: StateView) -> RouteDecision:
        execution = operation.execution
        if execution == "llm":
            if (
                "llm" not in self._available_executors
                or "primary" not in self._available_backends
            ):
                raise RouteError("unavailable", operation.op_id)
            return RouteDecision(
                executor_kind="llm",
                executor_ref="llm",
                backend_ref="primary",
                policy_id=self._policy_id,
                policy_version=self._policy_version,
                reason="static_w_llm",
            )
        if execution in ("code", "tool"):
            if execution not in self._available_executors:
                raise RouteError("unavailable", operation.op_id)
            return RouteDecision(
                executor_kind=execution,
                executor_ref=execution,
                backend_ref=None,
                policy_id=self._policy_id,
                policy_version=self._policy_version,
                reason="static_w_" + execution,
            )
        # Неизвестный способ исполнения не маршрутизируется (защитно;
        # StaticPlanner отклоняет его раньше).
        raise RouteError("unavailable", operation.op_id)


__all__ = ["StaticRouter", "RouteError"]
