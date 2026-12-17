"""Файловый JSON StateStore: снимок задачи, lease и журнал попыток.

Границы durability (MVP, architecture.md §4.6 и «Правила W2»):

- снимок `state.json` создаётся атомарно без перезаписи: временный файл в том
  же каталоге, запись, flush, fsync, `os.link(tmp, state_path)`; `task_exists`
  выдаётся только при конфликте `os.link` с существующим `state.json`;
  коллизия временного имени (`O_EXCL` open) — `io_error` (не `task_exists`),
  чужой temp не удаляется;
- снимок заменяется атомарно: временный файл в том же каталоге, запись,
  flush, fsync, необязательный предохранитель `pre_replace_guard`,
  `os.replace`; точка линеаризации — сам `os.replace` (политика в docstring
  `TaskLease.commit`); коллизия временного имени (`O_EXCL` open) — `io_error`;
- очистка временных файлов и lock — best-effort: убирается только temp,
  успешно созданный этим вызовом; сбой самой очистки не маскирует первичный
  отказ и не меняет его код; остаточные артефакты требуют явного offline
  cleanup (остаточный lock виден как `lease_held` при следующем захвате);
- итог `finish` сверяется каноническими байтами JSON (точные типы, без
  Python-приведения `True == 1`, `1 == 1.0`); сохраняется вычисленная
  проекция `build_task_result`; finished-снимок при чтении проверяется той
  же проекцией (`corrupt_state` при расхождении);
- `attempts.jsonl` — отдельный append-журнал, не одна транзакция со снимком;
  сначала фиксируется состояние, затем журнал; ошибка журнала не меняет
  состояние; append журнала не транзакционен: откат JSONL не обещается
  (строка может остаться частичной), runtime не повторяет append после сбоя;
  непустой хвост без завершающего LF или дубль ключа `(op_id, attempt)` —
  `corrupt_journal`; журнал принимает только `op_id` плана текущего снимка
  под lease (`invalid_attempt`); при чтении каждая строка также сверяется с
  `op_id` плана текущего снимка — чужой `op_id` в корректной области даёт
  `corrupt_journal`;
- эксклюзивный писатель на задачу (`lease.lock`); lease — owner-only:
  `O_EXCL` охраняет отдельные захваты; параллельное использование одного
  экземпляра lease и живое снятие lock вне гарантии; commit и запись журнала
  проверяют владение lease и при освобождённом lease, исчезнувшем lock
  (`ENOENT`/`ENOTDIR`) или чужом/отсутствующем токене (включая битый JSON,
  дубли ключей, `NaN`/бесконечности, `RecursionError`, не-UTF-8 и не-dict)
  дают `lease_lost`; прочие ошибки чтения lock (`EIO`, `EACCES` и т.п.)
  типизируются как `io_error`, ошибки формы пути (`ENAMETOOLONG`, `EINVAL`) —
  `invalid_path`; `release` остаётся best-effort (любая ошибка глотается и не
  маскирует первичное исключение тела `with`);
- владение не «воруется»: `lease.lock` с чужим/протухшим токеном не удаляется
  автоматически; протухший lock после краха снимается явно (offline cleanup —
  удаление файла оператором), после чего задача снова может взять lease;
- компоненты пути области и `task_id` кодируются инъективно: безопасные
  (`[a-z0-9][a-z0-9._-]*`) используются как есть, прочие — `~` + hex UTF-8;
  длина закодированного компонента ограничена 255 байтами; полная длина
  пути каталога задачи с резервом 64 байта под служебные имена файлов
  ограничена 1024 байтами (PATH_MAX на macOS); нарушения — типизированный
  отказ `invalid_shape` (детали `task_id`/`scope`/`path_length`);
- `root` — доверенная предпосылка: валидный каталог, предоставляемый
  вызывающим; store проверяет только компоненты, которые генерирует сам.
  ФС-ошибки длины/формы пути (`ENAMETOOLONG`, `EINVAL`) и прочие path-ошибки
  типизируются как `StateError("invalid_path")`: пробы существования в
  `create`/`lease` идут через `_path_exists` по `stat` (ENOENT/ENOTDIR →
  False, shape errno → `invalid_path`, прочие OSError → `io_error`;
  поведение не зависит от версии `pathlib.Path.exists()`); создание каталога
  и файла снимка (`create`), создание lock (`lease`) и открытие журнала
  (`record_attempt`, раньше `journal_write_failed`) также дают
  `invalid_path`; `load`/`_read_attempts` для `ENAMETOOLONG`/`EINVAL` дают
  `invalid_path` раньше общего `corrupt_state`/`corrupt_journal` (ENOENT
  остаётся `unknown_task`/пустым журналом); прочие ФС-ошибки (`ENOSPC`,
  `EACCES`, `EIO` и т.п.) на границах `create`/`lease`/`commit` (mkdir,
  open/write/fsync временного файла и lock, link, replace) типизируются как
  `StateError("io_error")`; прямые чтения: `load` — `ENOENT` → `unknown_task`,
  shape errno → `invalid_path`, прочие ошибки чтения → `corrupt_state`;
  `_read_attempts` — `ENOENT` → пустой журнал, shape → `invalid_path`,
  прочие → `corrupt_journal`; отказ ФС-границы fail-closed (снимок не
  изменён; temp/lock убираются best-effort, сбой очистки не маскирует
  первичный отказ и не меняет его код); сырые `OSError` через границу не
  проходят;
- `op_errors` снимка хранит коды ошибок терминальных непринятых операций
  (`failed`/`blocked`/`rejected`);
- runtime после захвата lease перечитывает снимок и требует pristine;
  pristine включает журнал: под lease журнал обязан быть пустым и целостным;
  не-pristine снимок или непустой/повреждённый журнал отклоняются кодом
  `task_not_pristine` до вызовов исполнителя и записей журнала.
"""

from __future__ import annotations

import errno
import json
import os
import re
import stat
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from .contracts import (
    AcceptedOutput,
    ContractError,
    ExecutionPlan,
    OP_STATUSES,
    OpOutcome,
    OutputRef,
    PlanError,
    SCHEMA_VERSION,
    StateView,
    TaskResult,
    TaskSpec,
    _check_text,
    _is_exact_int,
    _parse_finite_float,
    _reject_constant,
    _reject_duplicate_pairs,
    canonical_json,
    task_from_json,
    to_json_value,
)
from .refs import build_task_result
from .telemetry import AttemptRecord

# Терминальные статусы операций (всё, кроме pending).
_TERMINAL_OP_STATUSES = frozenset(OP_STATUSES - {"pending"})

_TASK_STATUSES = frozenset({"running", "finished"})

# Статусы операции, для которых допустим код ошибки в op_errors.
_OP_ERROR_STATUSES = frozenset({"failed", "blocked", "rejected"})

_STATE_KEYS = frozenset(
    {
        "schema_version",
        "scope",
        "task_id",
        "revision",
        "status",
        "calls_used",
        "error",
        "plan",
        "ops",
        "op_errors",
        "result",
    }
)
_SCOPE_KEYS = frozenset({"run_id", "variant", "block_id"})
_OPS_ENTRY_KEYS = frozenset({"status", "output"})
_OUTPUT_KEYS = frozenset({"task_id", "op_id", "revision", "value"})
_RESULT_KEYS = frozenset(
    {"task_id", "status", "source", "revision", "value", "error"}
)
_SOURCE_KEYS = frozenset({"op_id", "pointer"})

_ATTEMPT_FIELDS = (
    "run_id",
    "variant",
    "block_id",
    "task_id",
    "op_id",
    "attempt",
    "status",
    "started_ns",
    "finished_ns",
    "duration_ns",
    "calls",
    "route_id",
    "executor_ref",
    "backend_ref",
    "route_reason",
    "device",
    "executor_version",
    "error",
)
_ATTEMPT_KEYS = frozenset(_ATTEMPT_FIELDS)

_SAFE_COMPONENT_RE = re.compile(r"[a-z0-9][a-z0-9._-]*")

# ФС-ошибки длины/формы пути, которые store типизирует как invalid_path.
_PATH_SHAPE_ERRNOS = frozenset({errno.ENAMETOOLONG, errno.EINVAL})


class StateError(Exception):
    """Типизированная ошибка StateStore с устойчивым кодом."""

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        self.detail = detail
        parts = ["state_error", "code=" + str(code)]
        if detail:
            parts.append("detail=" + str(detail))
        super().__init__(" ".join(parts))


def _fs_state_error(exc: OSError) -> StateError:
    """Типизировать ФС-ошибку границы store.

    Приоритет — форма пути: `ENAMETOOLONG`/`EINVAL` → `invalid_path`;
    прочие errno (`ENOSPC`, `EACCES`, `EIO` и т.п.) → `io_error`.
    """
    if exc.errno in _PATH_SHAPE_ERRNOS:
        return StateError("invalid_path", "path")
    return StateError("io_error")


def _read_lock_token(lock_path: Path) -> str | None:
    """Строго прочитать token владельца из lock-файла.

    Сигнал потери владения (не-UTF-8, повреждённый/нестрогий JSON с дублями
    ключей или `NaN`/бесконечностями, слишком глубокая вложенность, не-dict,
    отсутствующий или нестроковый token) — `None`. ФС-ошибки чтения:
    `ENOENT`/`ENOTDIR` — тоже `None` (lock исчез); shape errno —
    `StateError("invalid_path")`; прочие — `StateError("io_error")`.
    """
    try:
        raw = lock_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR):
            return None
        raise _fs_state_error(exc) from None
    try:
        data = json.loads(
            raw,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_float=_parse_finite_float,
            parse_constant=_reject_constant,
        )
    except (PlanError, ValueError, TypeError, RecursionError):
        return None
    if type(data) is not dict:
        return None
    token = data.get("token")
    if type(token) is not str:
        return None
    return token


def _ensure_dir(path: Path) -> None:
    """Создать каталог явной mkdir/stat-логикой по компонентам от корня.

    Без version-dependent `Path.mkdir(parents=True, exist_ok=True)` и
    `os.path.isdir`: `os.mkdir` каждого компонента; `FileExistsError` →
    `os.stat` компонента (не каталог → `io_error`; shape errno →
    `invalid_path`; прочие OSError → `io_error`; каталог → продолжить);
    прочие OSError mkdir → `_fs_state_error`.
    """
    parts = list(path.parts)
    if path.anchor:
        current = Path(path.anchor)
        parts = parts[1:]
    else:
        current = Path()
    for name in parts:
        current = current / name
        try:
            os.mkdir(str(current))
        except FileExistsError:
            try:
                info = os.stat(str(current))
            except OSError as exc:
                raise _fs_state_error(exc) from None
            if not stat.S_ISDIR(info.st_mode):
                raise StateError("io_error")
        except OSError as exc:
            raise _fs_state_error(exc) from None


def _path_exists(path: Path) -> bool:
    """Проверить существование пути через `stat`, типизируя ФС-ошибки.

    `pathlib.Path.exists()` в разных версиях Python по-разному подавляет
    ошибки длины/формы пути, поэтому проба идёт через `path.stat()`.
    Отсутствие пути (ENOENT/ENOTDIR) — False; shape errno (`ENAMETOOLONG`,
    `EINVAL`) — `invalid_path`; прочие OSError — `io_error`.
    """
    try:
        path.stat()
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR):
            return False
        raise _fs_state_error(exc) from None
    return True


def _encode_component(component: str) -> str:
    """Инъективно закодировать компонент пути, безопасный для любой ФС."""
    if _SAFE_COMPONENT_RE.fullmatch(component) is not None:
        return component
    return "~" + component.encode("utf-8").hex()


def _check_component(value, detail):
    """Проверить безопасный компонент пути: точный str, UTF-8, без разделителей."""
    if type(value) is str:
        pass
    elif isinstance(value, str):
        raise ContractError("invalid_shape", detail)
    else:
        raise ContractError("invalid_shape", detail)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ContractError("invalid_shape", detail) from None
    if not value.strip() or value != value.strip():
        raise ContractError("invalid_shape", detail)
    if value in (".", ".."):
        raise ContractError("invalid_shape", detail)
    for forbidden in ("/", "\\", "\0"):
        if forbidden in value:
            raise ContractError("invalid_shape", detail)
    encoded = _encode_component(value)
    if len(encoded.encode("utf-8")) > 255:
        raise ContractError("invalid_shape", detail)


@dataclass(frozen=True)
class ExecutionScope:
    """Область изоляции StateStore: прогон, вариант, блок эксперимента."""

    run_id: str
    variant: str
    block_id: str

    def __post_init__(self):
        _check_component(self.run_id, "scope")
        _check_component(self.variant, "scope")
        _check_component(self.block_id, "scope")


def _require_scope(scope):
    if not isinstance(scope, ExecutionScope):
        raise ContractError("invalid_shape", "scope")


def _outcome_shape_valid(outcome):
    """Структурная проверка OpOutcome (защита от мутировавшего объекта)."""
    if not isinstance(outcome, OpOutcome):
        return False
    if type(outcome.status) is not str or outcome.status not in OP_STATUSES:
        return False
    if outcome.status == "accepted":
        return isinstance(outcome.output, AcceptedOutput)
    return outcome.output is None


@dataclass(frozen=True)
class TaskState:
    """Снимок состояния одной задачи в одной области."""

    scope: ExecutionScope
    task_id: str
    revision: int
    status: str
    plan: TaskSpec
    ops: Mapping[str, OpOutcome]
    calls_used: int
    result: TaskResult | None
    error: str | None
    op_errors: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.scope, ExecutionScope):
            raise ContractError("invalid_shape", "scope")
        _check_component(self.task_id, "task_id")
        if not isinstance(self.plan, TaskSpec):
            raise ContractError("invalid_shape", "plan")
        if self.plan.task_id != self.task_id:
            raise ContractError("invalid_shape", "plan")
        if not _is_exact_int(self.revision) or self.revision < 1:
            raise ContractError("invalid_shape", "revision")
        _check_text(self.status, "status")
        if self.status not in _TASK_STATUSES:
            raise ContractError("invalid_shape", "status")
        if not _is_exact_int(self.calls_used) or self.calls_used < 0:
            raise ContractError("invalid_shape", "calls_used")
        if self.error is not None:
            _check_text(self.error, "error")
        if not isinstance(self.ops, Mapping):
            raise ContractError("invalid_shape", "ops")
        plan_op_ids = {operation.op_id for operation in self.plan.operations}
        copied = {}
        for key, outcome in self.ops.items():
            _check_text(key, "ops")
            if not _outcome_shape_valid(outcome):
                raise ContractError("invalid_shape", "ops")
            if key not in plan_op_ids:
                raise ContractError("invalid_shape", "ops")
            if outcome.status == "accepted":
                output = outcome.output
                if output.task_id != self.task_id:
                    raise ContractError("invalid_shape", "ops")
                if output.op_id != key:
                    raise ContractError("invalid_shape", "ops")
                if not _is_exact_int(output.revision):
                    raise ContractError("invalid_shape", "ops")
                if not 1 <= output.revision <= self.revision:
                    raise ContractError("invalid_shape", "ops")
            copied[key] = outcome
        if set(copied.keys()) != plan_op_ids:
            raise ContractError("invalid_shape", "ops")
        object.__setattr__(self, "ops", MappingProxyType(copied))
        if not isinstance(self.op_errors, Mapping):
            raise ContractError("invalid_shape", "op_errors")
        copied_errors = {}
        for key, code in self.op_errors.items():
            _check_text(key, "op_errors")
            if key not in plan_op_ids:
                raise ContractError("invalid_shape", "op_errors")
            _check_text(code, "op_errors")
            if not code.strip():
                raise ContractError("invalid_shape", "op_errors")
            if copied[key].status not in _OP_ERROR_STATUSES:
                raise ContractError("invalid_shape", "op_errors")
            copied_errors[key] = code
        object.__setattr__(
            self, "op_errors", MappingProxyType(copied_errors)
        )
        if self.status == "running":
            if self.result is not None:
                raise ContractError("invalid_shape", "result")
        else:
            if not isinstance(self.result, TaskResult):
                raise ContractError("invalid_shape", "result")
            if self.result.task_id != self.task_id:
                raise ContractError("invalid_shape", "result")
            for outcome in copied.values():
                if outcome.status == "pending":
                    raise ContractError("invalid_shape", "result")


@dataclass(frozen=True)
class StateChanges:
    """Изменения снимка, применяемые одним commit."""

    ops: Mapping[str, OpOutcome] = field(default_factory=dict)
    calls_used: int | None = None
    finish: TaskResult | None = None
    error: str | None = None
    op_errors: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.ops, Mapping):
            raise ContractError("invalid_shape", "changes")
        copied = {}
        for key, value in self.ops.items():
            _check_text(key, "changes")
            if not isinstance(value, OpOutcome):
                raise ContractError("invalid_shape", "changes")
            copied[key] = value
        object.__setattr__(self, "ops", MappingProxyType(copied))
        if self.calls_used is not None:
            if not _is_exact_int(self.calls_used) or self.calls_used < 0:
                raise ContractError("invalid_shape", "changes")
        if self.finish is not None and not isinstance(self.finish, TaskResult):
            raise ContractError("invalid_shape", "changes")
        if self.error is not None:
            _check_text(self.error, "changes")
        if not isinstance(self.op_errors, Mapping):
            raise ContractError("invalid_shape", "changes")
        copied_errors = {}
        for key, code in self.op_errors.items():
            _check_text(key, "changes")
            _check_text(code, "changes")
            if not code.strip():
                raise ContractError("invalid_shape", "changes")
            copied_errors[key] = code
        object.__setattr__(
            self, "op_errors", MappingProxyType(copied_errors)
        )


def _output_to_json(output):
    if output is None:
        return None
    return {
        "task_id": output.task_id,
        "op_id": output.op_id,
        "revision": output.revision,
        "value": to_json_value(output.value),
    }


def _result_to_json(result):
    if result is None:
        return None
    return {
        "task_id": result.task_id,
        "status": result.status,
        "source": {
            "op_id": result.source.op_id,
            "pointer": result.source.pointer,
        },
        "revision": result.revision,
        "value": to_json_value(result.value),
        "error": result.error,
    }


def _operation_to_json(operation):
    return {
        "op_id": operation.op_id,
        "kind": operation.kind,
        "execution": operation.execution,
        "inputs": to_json_value(operation.inputs),
        "input_types": to_json_value(operation.input_types),
        "verifier_id": operation.verifier_id,
        "limits": {
            "deadline_ns": operation.limits.deadline_ns,
            "max_calls": operation.limits.max_calls,
        },
        "effect": operation.effect,
        "depends_on": list(operation.depends_on),
        "input_refs": [{"ref": item.ref} for item in operation.input_refs],
        "output_schema": (
            None
            if operation.output_schema is None
            else to_json_value(operation.output_schema)
        ),
        "cacheable": operation.cacheable,
        "retry_policy": {"max_attempts": operation.retry_policy.max_attempts},
    }


def _plan_to_json(task):
    return {
        "schema_version": task.schema_version,
        "task_id": task.task_id,
        "goal": task.goal,
        "workspace_ref": task.workspace_ref,
        "limits": {
            "deadline_ns": task.limits.deadline_ns,
            "max_calls": task.limits.max_calls,
        },
        "result_ref": {
            "$ref": {
                "op_id": task.result_ref.op_id,
                "pointer": task.result_ref.pointer,
            }
        },
        "metadata": to_json_value(task.metadata),
        "operations": [
            _operation_to_json(operation) for operation in task.operations
        ],
    }


def _state_to_json(state):
    return {
        "schema_version": SCHEMA_VERSION,
        "scope": {
            "run_id": state.scope.run_id,
            "variant": state.scope.variant,
            "block_id": state.scope.block_id,
        },
        "task_id": state.task_id,
        "revision": state.revision,
        "status": state.status,
        "calls_used": state.calls_used,
        "error": state.error,
        "plan": _plan_to_json(state.plan),
        "ops": {
            key: {
                "status": outcome.status,
                "output": _output_to_json(outcome.output),
            }
            for key, outcome in sorted(state.ops.items())
        },
        "op_errors": {
            key: state.op_errors[key] for key in sorted(state.op_errors)
        },
        "result": _result_to_json(state.result),
    }


def _attempt_to_json(record):
    return {name: getattr(record, name) for name in _ATTEMPT_FIELDS}


def _have_exact_keys(mapping, keys):
    return type(mapping) is dict and set(mapping.keys()) == keys


def _atomic_create_text(path: Path, text: str):
    """Атомарное создание файла без перезаписи: временный файл, fsync, link."""
    tmp_path = path.parent / (
        "." + path.name + "." + uuid.uuid4().hex + ".tmp"
    )
    payload = text.encode("utf-8")
    fd = -1
    created = False
    try:
        try:
            fd = os.open(
                str(tmp_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
            )
        except FileExistsError:
            # Коллизия временного имени: чужой temp не трогаем.
            raise StateError("io_error") from None
        except OSError as exc:
            raise _fs_state_error(exc) from None
        created = True
        try:
            handle = os.fdopen(fd, "wb")
            fd = -1
            try:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            finally:
                # Закрытие — best-effort cleanup: ошибка close не маскирует
                # первичный write/flush/fsync OSError.
                try:
                    handle.close()
                except OSError:
                    pass
        except OSError as exc:
            raise _fs_state_error(exc) from None
        try:
            os.link(str(tmp_path), str(path))
        except FileExistsError:
            # Конфликт только от link: state.json уже существует.
            raise StateError("task_exists", "task") from None
        except OSError as exc:
            raise _fs_state_error(exc) from None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if created:
            try:
                os.unlink(str(tmp_path))
            except OSError:
                pass


def _atomic_write_text(path: Path, text: str, pre_replace_guard=None):
    """Атомарная замена файла: временный файл рядом, fsync, guard, os.replace."""
    tmp_path = path.parent / (
        "." + path.name + "." + uuid.uuid4().hex + ".tmp"
    )
    payload = text.encode("utf-8")
    fd = -1
    created = False
    try:
        try:
            fd = os.open(
                str(tmp_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
            )
        except FileExistsError:
            # Коллизия временного имени: чужой temp не трогаем.
            raise StateError("io_error") from None
        except OSError as exc:
            raise _fs_state_error(exc) from None
        created = True
        try:
            handle = os.fdopen(fd, "wb")
            fd = -1
            try:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            finally:
                # Закрытие — best-effort cleanup: ошибка close не маскирует
                # первичный write/flush/fsync OSError.
                try:
                    handle.close()
                except OSError:
                    pass
        except OSError as exc:
            raise _fs_state_error(exc) from None
        if pre_replace_guard is not None:
            pre_replace_guard()
        try:
            os.replace(str(tmp_path), str(path))
        except OSError as exc:
            raise _fs_state_error(exc) from None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if created:
            try:
                os.unlink(str(tmp_path))
            except OSError:
                pass


class TaskLease:
    """Эксклюзивное владение задачей (owner-only).

    Lock-файл `lease.lock` создаётся с O_EXCL; содержимое — токен владельца,
    pid и календарное время создания (только метаданные). `O_EXCL` охраняет
    отдельные захваты; параллельное использование одного экземпляра lease и
    живое снятие lock вне гарантии; протухший lock снимается явно (offline
    cleanup). Владение не «воруется»: release удаляет lock только при
    совпадении токена.
    """

    def __init__(self, store, scope, task_id, token, lock_path):
        self._store = store
        self._scope = scope
        self._task_id = task_id
        self.token = token
        self.lock_path = lock_path
        self._released = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.release()
        except Exception:
            # release best-effort и никогда не маскирует первичное исключение
            # тела with (на случай подмены/неожиданной ошибки).
            pass
        return False

    def state(self) -> TaskState:
        return self._store.load(self._scope, self._task_id)

    def _require_ownership(self) -> None:
        """Проверить, что lease не освобождён и lock принадлежит этому lease.

        Утрата владения (освобождённый lease, исчезнувший lock `ENOENT`/
        `ENOTDIR`, битый JSON, чужой/отсутствующий токен) — `lease_lost`;
        прочие ФС-ошибки чтения lock типизируются `_fs_state_error`
        (`invalid_path` при shape-errno, иначе `io_error`).
        """
        if self._released:
            raise StateError("lease_lost")
        token = _read_lock_token(self.lock_path)
        if token is None or token != self.token:
            raise StateError("lease_lost")

    def _serialize_state(self, state) -> str:
        """Каноническая сериализация снимка перед заменой файла."""
        return canonical_json(_state_to_json(state))

    def commit(
        self, expected_revision, changes: StateChanges,
        pre_replace_guard=None,
    ) -> TaskState:
        """Зафиксировать изменения снимка атомарной заменой.

        Точка линеаризации — `os.replace`: замена считается мгновенной;
        пересечение границы бюджета во время `os.replace` не отменяет
        фиксацию. `pre_replace_guard` (callable без аргументов) вызывается под
        владением после сериализации, записи временного файла и fsync,
        непосредственно перед `os.replace`; его исключение отменяет фиксацию:
        временный файл удаляется, снимок не меняется. Итог `finish`
        сверяется каноническими байтами JSON, сохраняется вычисленная
        проекция.
        """
        self._require_ownership()
        if not isinstance(changes, StateChanges):
            raise StateError("invalid_changes", "changes")
        current = self._store.load(self._scope, self._task_id)
        if (
            not _is_exact_int(expected_revision)
            or current.revision != expected_revision
        ):
            raise StateError("revision_conflict", "revision")
        new_revision = expected_revision + 1
        plan_op_ids = {
            operation.op_id for operation in current.plan.operations
        }

        updated_ops = dict(current.ops)
        for key in sorted(changes.ops.keys(), key=str):
            outcome = changes.ops[key]
            if not _outcome_shape_valid(outcome):
                raise StateError("invalid_changes", "outcome")
            if key not in plan_op_ids:
                raise StateError("invalid_changes", "ops")
            if current.ops[key].status != "pending":
                raise StateError("invalid_transition", key)
            if outcome.status not in _TERMINAL_OP_STATUSES:
                raise StateError("invalid_changes", "outcome")
            if outcome.status == "accepted":
                output = outcome.output
                if output.task_id != self._task_id:
                    raise StateError("invalid_changes", "output")
                if output.op_id != key:
                    raise StateError("invalid_changes", "output")
                if not _is_exact_int(output.revision):
                    raise StateError("invalid_changes", "output")
                if output.revision != new_revision:
                    raise StateError("invalid_changes", "output")
            updated_ops[key] = outcome

        if changes.calls_used is not None:
            if not _is_exact_int(changes.calls_used):
                raise StateError("invalid_changes", "calls_used")
            if changes.calls_used < current.calls_used:
                raise StateError("invalid_changes", "calls_used")
            new_calls = changes.calls_used
        else:
            new_calls = current.calls_used

        if changes.error is not None:
            if type(changes.error) is not str:
                raise StateError("invalid_changes", "error")
            try:
                changes.error.encode("utf-8")
            except UnicodeEncodeError:
                raise StateError("invalid_changes", "error") from None
            new_error = changes.error
        else:
            new_error = current.error

        new_op_errors = dict(current.op_errors)
        for key in sorted(changes.op_errors.keys(), key=str):
            if key not in plan_op_ids:
                raise StateError("invalid_changes", "op_errors")
            if updated_ops[key].status not in _OP_ERROR_STATUSES:
                raise StateError("invalid_changes", "op_errors")
            new_op_errors[key] = changes.op_errors[key]

        new_status = current.status
        new_result = current.result
        if changes.finish is not None:
            if current.status != "running":
                raise StateError("already_finished")
            if not isinstance(changes.finish, TaskResult):
                raise StateError("invalid_changes", "finish")
            if changes.finish.task_id != self._task_id:
                raise StateError("invalid_changes", "finish")
            for key in sorted(updated_ops.keys()):
                if updated_ops[key].status == "pending":
                    raise StateError("invalid_changes", "finish")
            # Каноническая сверка итога: снимок принимает только проекцию
            # build_task_result от обновлённой карты исходов; сравнение — по
            # каноническим байтам JSON (точные типы, без Python-приведения).
            expected = build_task_result(
                ExecutionPlan(task=current.plan), updated_ops
            )
            if canonical_json(_result_to_json(changes.finish)) != (
                canonical_json(_result_to_json(expected))
            ):
                raise StateError("invalid_changes", "finish")
            new_status = "finished"
            new_result = expected

        new_state = TaskState(
            scope=current.scope,
            task_id=current.task_id,
            revision=new_revision,
            status=new_status,
            plan=current.plan,
            ops=updated_ops,
            calls_used=new_calls,
            result=new_result,
            error=new_error,
            op_errors=new_op_errors,
        )
        # Сериализация до замены файла: ошибка не меняет снимок на диске.
        text = self._serialize_state(new_state)
        state_path = self._store._state_path(self._scope, self._task_id)
        _atomic_write_text(
            state_path, text, pre_replace_guard=pre_replace_guard
        )
        return new_state

    def record_attempt(self, record) -> None:
        """Записать терминальную запись попытки под владением этим lease."""
        self._require_ownership()
        if not isinstance(record, AttemptRecord):
            raise StateError("invalid_attempt", "record")
        if (
            record.run_id != self._scope.run_id
            or record.variant != self._scope.variant
            or record.block_id != self._scope.block_id
        ):
            raise StateError("invalid_attempt", "scope")
        if record.task_id != self._task_id:
            raise StateError("invalid_attempt", "task")
        current = self.state()
        plan_op_ids = {
            operation.op_id for operation in current.plan.operations
        }
        if record.op_id not in plan_op_ids:
            raise StateError("invalid_attempt", "op_id")
        journal_path = self._store._journal_path(
            self._scope, self._task_id
        )
        existing = self._store._read_attempts(
            journal_path, self._scope, self._task_id, plan_op_ids
        )
        for item in existing:
            if item.op_id == record.op_id and item.attempt == record.attempt:
                raise StateError("duplicate_attempt", "attempt")
        try:
            line = canonical_json(_attempt_to_json(record)) + "\n"
        except ContractError as exc:
            if exc.code == "serialization_failed":
                raise
            raise StateError("invalid_attempt", "record") from None
        try:
            with open(journal_path, "a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            if exc.errno in _PATH_SHAPE_ERRNOS:
                raise StateError("invalid_path", "path") from None
            raise StateError("journal_write_failed", "journal") from None

    def release(self):
        if self._released:
            return
        self._released = True
        try:
            token = _read_lock_token(self.lock_path)
            if token is None or token != self.token:
                return
            self.lock_path.unlink()
        except Exception:
            # Полностью best-effort: любая ошибка (ФС, декодирование,
            # неожиданная) глотается; владение ничьё не удаляется.
            return


class StateStore:
    """Файловое JSON-хранилище состояния задач по областям."""

    def __init__(self, root):
        if not isinstance(root, (str, os.PathLike)):
            raise ContractError("invalid_shape", "root")
        if isinstance(root, str) and not root.strip():
            raise ContractError("invalid_shape", "root")
        self.root = Path(root)

    def _task_dir(self, scope, task_id) -> Path:
        _require_scope(scope)
        _check_component(task_id, "task_id")
        path = (
            self.root
            / _encode_component(scope.run_id)
            / _encode_component(scope.variant)
            / _encode_component(scope.block_id)
            / _encode_component(task_id)
        )
        try:
            length = len(os.fsencode(str(path)))
        except (UnicodeEncodeError, TypeError):
            raise ContractError("invalid_shape", "path_length") from None
        # Резерв 64 байта под служебные имена файлов (.state.json.<hex>.tmp).
        if length + 64 > 1024:
            raise ContractError("invalid_shape", "path_length")
        return path

    def _state_path(self, scope, task_id) -> Path:
        return self._task_dir(scope, task_id) / "state.json"

    def _journal_path(self, scope, task_id) -> Path:
        return self._task_dir(scope, task_id) / "attempts.jsonl"

    def _atomic_create_text(self, path: Path, text: str):
        _atomic_create_text(path, text)

    def create(self, scope, task: TaskSpec) -> TaskState:
        _require_scope(scope)
        if not isinstance(task, TaskSpec):
            raise ContractError("invalid_shape", "task")
        _check_component(task.task_id, "task_id")
        # Структурная совместимость с load: строгая JSON-граница должна
        # принять то, что будет записано в снимок (до публикации файла).
        # Сериализация каноническая; её ошибка serialization_failed
        # пробрасывается как есть, несовместимая форма — invalid_shape/task.
        try:
            task_from_json(canonical_json(_plan_to_json(task)))
        except PlanError:
            raise ContractError("invalid_shape", "task") from None
        op_ids = [operation.op_id for operation in task.operations]
        if len(set(op_ids)) != len(op_ids):
            raise ContractError("invalid_shape", "plan")
        ops = {op_id: OpOutcome("pending") for op_id in op_ids}
        state = TaskState(
            scope=scope,
            task_id=task.task_id,
            revision=1,
            status="running",
            plan=task,
            ops=ops,
            calls_used=0,
            result=None,
            error=None,
        )
        state_path = self._state_path(scope, task.task_id)
        text = canonical_json(_state_to_json(state))
        _ensure_dir(state_path.parent)
        self._atomic_create_text(state_path, text)
        return state

    def load(self, scope, task_id) -> TaskState:
        _require_scope(scope)
        _check_component(task_id, "task_id")
        state_path = self._state_path(scope, task_id)
        try:
            raw = state_path.read_bytes()
        except FileNotFoundError:
            raise StateError("unknown_task", "task") from None
        except OSError as exc:
            if exc.errno in _PATH_SHAPE_ERRNOS:
                raise StateError("invalid_path", "path") from None
            raise StateError("corrupt_state", "state") from None
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise StateError("corrupt_state", "state") from None
        try:
            root = json.loads(
                text,
                object_pairs_hook=_reject_duplicate_pairs,
                parse_float=_parse_finite_float,
                parse_constant=_reject_constant,
            )
        except (PlanError, ValueError, TypeError, RecursionError):
            raise StateError("corrupt_state", "state") from None
        try:
            return _state_from_json(scope, task_id, root)
        except (
            ContractError,
            PlanError,
            ValueError,
            TypeError,
            OverflowError,
            RecursionError,
        ):
            raise StateError("corrupt_state", "state") from None

    def view(self, scope, task_id) -> StateView:
        state = self.load(scope, task_id)
        return StateView(task_id=state.task_id, revision=state.revision)

    def lease(self, scope, task_id) -> TaskLease:
        _require_scope(scope)
        _check_component(task_id, "task_id")
        state_path = self._state_path(scope, task_id)
        if not _path_exists(state_path):
            raise StateError("unknown_task", "task")
        lock_path = state_path.parent / "lease.lock"
        token = uuid.uuid4().hex
        payload = canonical_json(
            {
                "token": token,
                "pid": os.getpid(),
                "created_ns": time.time_ns(),
            }
        )
        try:
            fd = os.open(
                str(lock_path),
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o600,
            )
        except FileExistsError:
            raise StateError("lease_held", "task") from None
        except OSError as exc:
            raise _fs_state_error(exc) from None
        try:
            handle = os.fdopen(fd, "wb")
            fd = -1
            try:
                handle.write(payload.encode("utf-8"))
                handle.flush()
                os.fsync(handle.fileno())
            finally:
                try:
                    handle.close()
                except OSError:
                    pass
        except BaseException as exc:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                lock_path.unlink()
            except OSError:
                pass
            if isinstance(exc, OSError):
                raise _fs_state_error(exc) from None
            raise
        return self._make_lease(scope, task_id, token, lock_path)

    def _make_lease(self, scope, task_id, token, lock_path) -> TaskLease:
        return TaskLease(self, scope, task_id, token, lock_path)

    def commit(
        self, scope, task_id, expected_revision, changes: StateChanges
    ) -> TaskState:
        with self.lease(scope, task_id) as lease:
            return lease.commit(expected_revision, changes)

    def record_attempt(self, scope, record: AttemptRecord) -> None:
        _require_scope(scope)
        if not isinstance(record, AttemptRecord):
            raise StateError("invalid_attempt", "record")
        if (
            record.run_id != scope.run_id
            or record.variant != scope.variant
            or record.block_id != scope.block_id
        ):
            raise StateError("invalid_attempt", "scope")
        with self.lease(scope, record.task_id) as lease:
            lease.record_attempt(record)

    def attempts(self, scope, task_id) -> tuple[AttemptRecord, ...]:
        _require_scope(scope)
        _check_component(task_id, "task_id")
        state = self.load(scope, task_id)
        plan_op_ids = {
            operation.op_id for operation in state.plan.operations
        }
        journal_path = self._journal_path(scope, task_id)
        return tuple(
            self._read_attempts(
                journal_path, scope, task_id, plan_op_ids
            )
        )

    @staticmethod
    def _read_attempts(journal_path: Path, scope, task_id, plan_op_ids):
        try:
            raw = journal_path.read_bytes()
        except FileNotFoundError:
            return []
        except OSError as exc:
            if exc.errno in _PATH_SHAPE_ERRNOS:
                raise StateError("invalid_path", "path") from None
            raise StateError("corrupt_journal", "journal") from None
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise StateError("corrupt_journal", "journal") from None
        # Непустой хвост без завершающего LF — признак неполной записи.
        if text and not text.endswith("\n"):
            raise StateError("corrupt_journal", "journal")
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        records = []
        seen_keys = set()
        for line in lines:
            if line == "":
                raise StateError("corrupt_journal", "journal")
            try:
                data = json.loads(
                    line,
                    object_pairs_hook=_reject_duplicate_pairs,
                    parse_float=_parse_finite_float,
                    parse_constant=_reject_constant,
                )
            except (PlanError, ValueError, TypeError, RecursionError):
                raise StateError("corrupt_journal", "journal") from None
            if not _have_exact_keys(data, _ATTEMPT_KEYS):
                raise StateError("corrupt_journal", "journal")
            duration = data["duration_ns"]
            started = data["started_ns"]
            finished = data["finished_ns"]
            if (
                not _is_exact_int(duration)
                or not _is_exact_int(started)
                or not _is_exact_int(finished)
                or duration != finished - started
            ):
                raise StateError("corrupt_journal", "journal")
            record_data = {
                key: value
                for key, value in data.items()
                if key != "duration_ns"
            }
            try:
                record = AttemptRecord(**record_data)
            except ContractError:
                raise StateError("corrupt_journal", "journal") from None
            if (
                record.run_id != scope.run_id
                or record.variant != scope.variant
                or record.block_id != scope.block_id
                or record.task_id != task_id
                or record.op_id not in plan_op_ids
            ):
                raise StateError("corrupt_journal", "journal")
            key = (record.op_id, record.attempt)
            if key in seen_keys:
                raise StateError("corrupt_journal", "journal")
            seen_keys.add(key)
            records.append(record)
        return records


def _state_from_json(scope, task_id, root) -> TaskState:
    if not _have_exact_keys(root, _STATE_KEYS):
        raise ContractError("invalid_shape", "state")
    version = root["schema_version"]
    if not _is_exact_int(version) or version != SCHEMA_VERSION:
        raise ContractError("invalid_shape", "schema_version")
    if not _have_exact_keys(root["scope"], _SCOPE_KEYS):
        raise ContractError("invalid_shape", "scope")
    loaded_scope = ExecutionScope(
        run_id=root["scope"]["run_id"],
        variant=root["scope"]["variant"],
        block_id=root["scope"]["block_id"],
    )
    if loaded_scope != scope:
        raise ContractError("invalid_shape", "scope")
    if root["task_id"] != task_id or type(root["task_id"]) is not str:
        raise ContractError("invalid_shape", "task_id")
    plan_json = root["plan"]
    if type(plan_json) is not dict:
        raise ContractError("invalid_shape", "plan")
    plan = task_from_json(json.dumps(plan_json, ensure_ascii=False))
    raw_ops = root["ops"]
    if type(raw_ops) is not dict:
        raise ContractError("invalid_shape", "ops")
    ops = {}
    for key, entry in raw_ops.items():
        if type(key) is not str:
            raise ContractError("invalid_shape", "ops")
        if not _have_exact_keys(entry, _OPS_ENTRY_KEYS):
            raise ContractError("invalid_shape", "ops")
        raw_output = entry["output"]
        output = None
        if raw_output is not None:
            if not _have_exact_keys(raw_output, _OUTPUT_KEYS):
                raise ContractError("invalid_shape", "ops")
            output = AcceptedOutput(
                task_id=raw_output["task_id"],
                op_id=raw_output["op_id"],
                revision=raw_output["revision"],
                value=raw_output["value"],
            )
        ops[key] = OpOutcome(status=entry["status"], output=output)
    raw_result = root["result"]
    result = None
    if raw_result is not None:
        if not _have_exact_keys(raw_result, _RESULT_KEYS):
            raise ContractError("invalid_shape", "result")
        raw_source = raw_result["source"]
        if not _have_exact_keys(raw_source, _SOURCE_KEYS):
            raise ContractError("invalid_shape", "result")
        result = TaskResult(
            task_id=raw_result["task_id"],
            status=raw_result["status"],
            source=OutputRef(
                op_id=raw_source["op_id"],
                pointer=raw_source["pointer"],
            ),
            revision=raw_result["revision"],
            value=raw_result["value"],
            error=raw_result["error"],
        )
    state = TaskState(
        scope=loaded_scope,
        task_id=root["task_id"],
        revision=root["revision"],
        status=root["status"],
        plan=plan,
        ops=ops,
        calls_used=root["calls_used"],
        result=result,
        error=root["error"],
        op_errors=root["op_errors"],
    )
    # Finished-снимок проверяется той же проекцией, что и при фиксации:
    # каноническое сравнение ловит подмену JSON-типа (True ↔ 1 ↔ 1.0).
    if state.status == "finished":
        expected = build_task_result(
            ExecutionPlan(task=state.plan), state.ops
        )
        if canonical_json(_result_to_json(state.result)) != canonical_json(
            _result_to_json(expected)
        ):
            raise ContractError("invalid_shape", "result")
    return state


__all__ = [
    "ExecutionScope",
    "StateError",
    "TaskState",
    "StateChanges",
    "StateStore",
    "TaskLease",
]
