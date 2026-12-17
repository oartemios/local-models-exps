"""Минимальная телеметрия W2: запись попытки (AttemptRecord).

Полные события, интервалы и счётчики — W3 (architecture.md §4.9).
Единственный владелец терминальной записи попытки — runtime: ровно одна
запись на начатую попытку, включая исключение до маршрута и до вызова
исполнителя. `blocked`/`skipped` — исходы, не попытки: запись создаётся для
каждой операции, начатой в обработку, но не для неначатых при остановке.
"""

from __future__ import annotations

from dataclasses import dataclass

from .contracts import ContractError, _check_optional_text, _check_text

ATTEMPT_STATUSES = frozenset({"accepted", "rejected", "failed", "blocked", "error"})


def _check_id(value, detail):
    _check_text(value, detail)
    if not value.strip():
        raise ContractError("invalid_shape", detail)


def _is_exact_int(value):
    return type(value) is int


@dataclass(frozen=True)
class AttemptRecord:
    """Терминальная запись одной попытки операции в журнале JSONL.

    Идентификаторы области: run_id, variant, block_id, task_id, op_id, attempt.
    Маршрут (route_id, executor_ref, backend_ref, route_reason) — None до
    маршрута; device неизвестен для заглушек — None, не ноль. Время — на шкале
    внедрённых часов runtime (monotonic ns); длительность хранится в журнале
    явно (duration_ns = finished_ns - started_ns). Статус accepted требует
    calls >= 1 и error None.
    """

    run_id: str
    variant: str
    block_id: str
    task_id: str
    op_id: str
    attempt: int
    status: str
    started_ns: int
    finished_ns: int
    calls: int
    route_id: str | None = None
    executor_ref: str | None = None
    backend_ref: str | None = None
    route_reason: str | None = None
    device: str | None = None
    executor_version: str | None = None
    error: str | None = None

    def __post_init__(self):
        for name in ("run_id", "variant", "block_id", "task_id", "op_id"):
            _check_id(getattr(self, name), name)
        if not _is_exact_int(self.attempt) or self.attempt < 1:
            raise ContractError("invalid_shape", "attempt")
        _check_text(self.status, "status")
        if self.status not in ATTEMPT_STATUSES:
            raise ContractError("invalid_shape", "status")
        for name in ("started_ns", "finished_ns"):
            value = getattr(self, name)
            if not _is_exact_int(value) or value < 0:
                raise ContractError("invalid_shape", name)
        if self.finished_ns < self.started_ns:
            raise ContractError("invalid_shape", "finished_ns")
        if not _is_exact_int(self.calls) or self.calls < 0:
            raise ContractError("invalid_shape", "calls")
        for name in (
            "route_id",
            "executor_ref",
            "backend_ref",
            "route_reason",
            "device",
            "executor_version",
            "error",
        ):
            _check_optional_text(getattr(self, name), name)
        if self.status == "accepted" and (self.calls < 1 or self.error is not None):
            raise ContractError("invalid_shape", "accepted_attempt")

    @property
    def duration_ns(self) -> int:
        return self.finished_ns - self.started_ns


__all__ = ["AttemptRecord", "ATTEMPT_STATUSES"]