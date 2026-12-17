"""Публичные контракты харнеса, фиксация JSON-значений и строгая JSON-граница."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol, Tuple, Union

SCHEMA_VERSION = 1
MAX_DEPTH = 100

ExecutorKind = Literal["code", "tool", "llm"]
ExecutionStatus = Literal[
    "completed", "error", "timeout", "unavailable", "cancelled"
]
OpStatus = Literal[
    "pending", "accepted", "rejected", "failed", "blocked", "skipped"
]
TaskStatus = Literal["ready", "rejected", "blocked", "failed", "skipped"]
Effect = Literal["pure", "read", "write", "external"]
TypeName = Literal[
    "null", "boolean", "object", "array", "string", "integer", "number"
]

EXECUTION_KINDS = frozenset({"code", "tool", "llm"})
EFFECTS = frozenset({"pure", "read", "write", "external"})
EXECUTION_STATUSES = frozenset(
    {"completed", "error", "timeout", "unavailable", "cancelled"}
)
OP_STATUSES = frozenset(
    {"pending", "accepted", "rejected", "failed", "blocked", "skipped"}
)
TASK_STATUSES = frozenset({"ready", "rejected", "blocked", "failed", "skipped"})
TYPE_NAMES = frozenset(
    {"null", "boolean", "object", "array", "string", "integer", "number"}
)

J = Union[
    None,
    bool,
    int,
    float,
    str,
    Tuple["J", ...],
    Mapping[str, "J"],
]
Obj = Mapping[str, J]
TypeSpec = Union[TypeName, Tuple[TypeName, ...]]


def _fmt(prefix, code, op_id=None, path="", source=None, detail=""):
    parts = [prefix, "code=" + str(code)]
    if op_id is not None:
        parts.append("op_id=" + str(op_id))
    if path:
        parts.append("path=" + str(path))
    if source is not None:
        parts.append("source=" + str(source.op_id) + ":" + str(source.pointer))
    if detail:
        parts.append("detail=" + str(detail))
    return " ".join(parts)


class PlanError(Exception):
    """Отклонение плана StaticPlanner или JSON-границей."""

    def __init__(self, code: str, op_id: str | None = None, path: str = ""):
        self.code = code
        self.op_id = op_id
        self.path = path
        super().__init__(_fmt("plan_error", code, op_id=op_id, path=path))


class InputError(Exception):
    """Ошибка разрешения входа или JSON Pointer."""

    def __init__(
        self,
        code: str,
        op_id: str | None = None,
        path: str = "",
        source: OutputRef | None = None,
    ):
        self.code = code
        self.op_id = op_id
        self.path = path
        self.source = source
        super().__init__(
            _fmt("input_error", code, op_id=op_id, path=path, source=source)
        )


class ContractError(Exception):
    """Нарушение контракта фиксации или инварианта."""

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        self.detail = detail
        super().__init__(_fmt("contract_error", code, detail=detail))


def _is_exact_int(value):
    return type(value) is int


def _check_utf8(text):
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise ContractError("invalid_shape", "surrogate") from None


def _check_text(value, detail):
    if type(value) is str:
        _check_utf8(value)
        return
    if isinstance(value, str):
        raise ContractError("invalid_shape", "scalar_subclass")
    raise ContractError("invalid_shape", detail)


def _check_optional_text(value, detail):
    if value is None:
        return
    _check_text(value, detail)


def _check_text_tuple(value, detail):
    if not isinstance(value, tuple):
        raise ContractError("invalid_shape", detail)
    items = []
    for item in value:
        if type(item) is str:
            _check_utf8(item)
            items.append(item)
        elif isinstance(item, str):
            raise ContractError("invalid_shape", "scalar_subclass")
        else:
            raise ContractError("invalid_shape", detail)
    return tuple(items)


def _check_exact_scalar(value):
    """Проверить точный скаляр; вернуть True, если значение — скаляр."""
    if value is None:
        return True
    if type(value) is bool:
        return True
    if type(value) is int:
        return True
    if type(value) is float:
        if not math.isfinite(value):
            raise ContractError("invalid_shape", "non_finite_float")
        return True
    if type(value) is str:
        _check_utf8(value)
        return True
    if isinstance(value, (bool, int, float, str)):
        raise ContractError("invalid_shape", "scalar_subclass")
    return False


def _check_key(key):
    if type(key) is not str:
        if isinstance(key, str):
            raise ContractError("invalid_shape", "scalar_subclass")
        raise ContractError("invalid_shape", "non_string_key")
    _check_utf8(key)


def freeze(value, max_depth=MAX_DEPTH):
    """Зафиксировать JSON-значение; отдельный контракт ограничен max_depth.

    Предел по умолчанию — MAX_DEPTH (100) для одного JSON-контракта. Для
    композиции разрешённых входов ResolvedInputs используется 2 * MAX_DEPTH.
    """
    return _freeze(value, set(), 0, max_depth)


def _freeze(value, active, depth, max_depth):
    if _check_exact_scalar(value):
        return value
    if isinstance(value, Mapping):
        next_depth = depth + 1
        if next_depth > max_depth:
            raise ContractError("invalid_shape", "depth_limit")
        ident = id(value)
        if ident in active:
            raise ContractError("invalid_shape", "cycle")
        active.add(ident)
        try:
            copied = {}
            for key, item in value.items():
                _check_key(key)
                copied[key] = _freeze(item, active, next_depth, max_depth)
            return MappingProxyType(copied)
        finally:
            active.discard(ident)
    if isinstance(value, (list, tuple)):
        next_depth = depth + 1
        if next_depth > max_depth:
            raise ContractError("invalid_shape", "depth_limit")
        ident = id(value)
        if ident in active:
            raise ContractError("invalid_shape", "cycle")
        active.add(ident)
        try:
            return tuple(
                _freeze(item, active, next_depth, max_depth) for item in value
            )
        finally:
            active.discard(ident)
    raise ContractError("invalid_shape", "unsupported_type")


def to_json_value(value, max_depth=MAX_DEPTH):
    """Обратная проекция в свежие JSON-контейнеры; предел max_depth.

    По умолчанию действует MAX_DEPTH для отдельного контракта; проекция
    разрешённых входов (композиции ResolvedInputs) допускает 2 * MAX_DEPTH.
    """
    return _to_json_value(value, 0, max_depth)


def _to_json_value(value, depth, max_depth):
    if _check_exact_scalar(value):
        return value
    if isinstance(value, Mapping):
        next_depth = depth + 1
        if next_depth > max_depth:
            raise ContractError("invalid_shape", "depth_limit")
        result = {}
        for key, item in value.items():
            _check_key(key)
            result[key] = _to_json_value(item, next_depth, max_depth)
        return result
    if isinstance(value, (list, tuple)):
        next_depth = depth + 1
        if next_depth > max_depth:
            raise ContractError("invalid_shape", "depth_limit")
        return [
            _to_json_value(item, next_depth, max_depth) for item in value
        ]
    raise ContractError("invalid_shape", "unsupported_type")


def canonical_json(value):
    """Канонический JSON; проекция допускает глубину до 2 * MAX_DEPTH."""
    projected = to_json_value(
        freeze(value, max_depth=2 * MAX_DEPTH),
        max_depth=2 * MAX_DEPTH,
    )
    try:
        return json.dumps(
            projected,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (ValueError, TypeError, OverflowError, RecursionError):
        raise ContractError("serialization_failed") from None


# --- Контракты -------------------------------------------------------------


@dataclass(frozen=True)
class OutputRef:
    op_id: str
    pointer: str

    def __post_init__(self):
        _check_text(self.op_id, "op_id")
        _check_text(self.pointer, "pointer")


@dataclass(frozen=True)
class ArtifactRef:
    ref: str

    def __post_init__(self):
        _check_text(self.ref, "ref")


@dataclass(frozen=True)
class Limits:
    deadline_ns: int
    max_calls: int

    def __post_init__(self):
        if not _is_exact_int(self.deadline_ns):
            raise ContractError("invalid_shape", "deadline_ns")
        if not _is_exact_int(self.max_calls):
            raise ContractError("invalid_shape", "max_calls")


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 1

    def __post_init__(self):
        if not _is_exact_int(self.max_attempts):
            raise ContractError("invalid_shape", "max_attempts")


@dataclass(frozen=True)
class Operation:
    op_id: str
    kind: str
    execution: ExecutorKind
    inputs: Mapping
    input_types: Mapping
    verifier_id: str
    limits: Limits
    effect: Effect
    depends_on: tuple[str, ...] = ()
    input_refs: tuple[ArtifactRef, ...] = ()
    output_schema: Mapping | None = None
    cacheable: bool = False
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)

    def __post_init__(self):
        for name in ("op_id", "kind", "execution", "verifier_id", "effect"):
            _check_text(getattr(self, name), name)
        if not isinstance(self.inputs, Mapping):
            raise ContractError("invalid_shape", "inputs")
        if not isinstance(self.input_types, Mapping):
            raise ContractError("invalid_shape", "input_types")
        if not isinstance(self.limits, Limits):
            raise ContractError("invalid_shape", "limits")
        if not isinstance(self.retry_policy, RetryPolicy):
            raise ContractError("invalid_shape", "retry_policy")
        if not isinstance(self.depends_on, tuple):
            raise ContractError("invalid_shape", "depends_on")
        for dependency in self.depends_on:
            _check_text(dependency, "depends_on")
        if not isinstance(self.input_refs, tuple) or not all(
            isinstance(item, ArtifactRef) for item in self.input_refs
        ):
            raise ContractError("invalid_shape", "input_refs")
        if not isinstance(self.cacheable, bool):
            raise ContractError("invalid_shape", "cacheable")
        if self.output_schema is not None and not isinstance(
            self.output_schema, Mapping
        ):
            raise ContractError("invalid_shape", "output_schema")
        object.__setattr__(self, "inputs", freeze(self.inputs))
        object.__setattr__(self, "input_types", freeze(self.input_types))
        if self.output_schema is not None:
            object.__setattr__(self, "output_schema", freeze(self.output_schema))


@dataclass(frozen=True)
class TaskSpec:
    schema_version: int
    task_id: str
    goal: str
    operations: tuple[Operation, ...]
    workspace_ref: str
    limits: Limits
    result_ref: OutputRef
    metadata: Mapping = field(default_factory=dict)

    def __post_init__(self):
        if not _is_exact_int(self.schema_version):
            raise ContractError("invalid_shape", "schema_version")
        for name in ("task_id", "goal", "workspace_ref"):
            _check_text(getattr(self, name), name)
        if not isinstance(self.operations, tuple) or not all(
            isinstance(item, Operation) for item in self.operations
        ):
            raise ContractError("invalid_shape", "operations")
        if not isinstance(self.limits, Limits):
            raise ContractError("invalid_shape", "limits")
        if not isinstance(self.result_ref, OutputRef):
            raise ContractError("invalid_shape", "result_ref")
        if not isinstance(self.metadata, Mapping):
            raise ContractError("invalid_shape", "metadata")
        object.__setattr__(self, "metadata", freeze(self.metadata))


@dataclass(frozen=True)
class ExecutionPlan:
    task: TaskSpec

    def __post_init__(self):
        if not isinstance(self.task, TaskSpec):
            raise ContractError("invalid_shape", "task")


@dataclass(frozen=True)
class ExecutionResult:
    status: ExecutionStatus
    value: J
    executor_version: str
    raw_text: str | None = None
    finish_reason: str | None = None
    artifacts: tuple[ArtifactRef, ...] = ()
    dependencies: tuple[ArtifactRef, ...] = ()
    usage: Mapping | None = None
    error: str | None = None

    def __post_init__(self):
        _check_text(self.status, "status")
        if self.status not in EXECUTION_STATUSES:
            raise ContractError("invalid_shape", "status")
        _check_text(self.executor_version, "executor_version")
        for name in ("raw_text", "finish_reason", "error"):
            _check_optional_text(getattr(self, name), name)
        if not isinstance(self.artifacts, tuple) or not all(
            isinstance(item, ArtifactRef) for item in self.artifacts
        ):
            raise ContractError("invalid_shape", "artifacts")
        if not isinstance(self.dependencies, tuple) or not all(
            isinstance(item, ArtifactRef) for item in self.dependencies
        ):
            raise ContractError("invalid_shape", "dependencies")
        frozen_value = freeze(self.value)
        if self.status != "completed" and frozen_value is not None:
            raise ContractError("invalid_shape", "value_on_failure")
        object.__setattr__(self, "value", frozen_value)
        if self.usage is not None:
            if not isinstance(self.usage, Mapping):
                raise ContractError("invalid_shape", "usage")
            object.__setattr__(self, "usage", freeze(self.usage))


@dataclass(frozen=True)
class Verdict:
    accepted: bool
    status: str
    verifier_version: str
    bad_fields: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()
    evidence_refs: tuple[ArtifactRef, ...] = ()
    retryable: bool = False

    def __post_init__(self):
        if type(self.accepted) is not bool:
            raise ContractError("invalid_verdict")
        _check_text(self.status, "status")
        _check_text(self.verifier_version, "verifier_version")
        if self.status not in ("accepted", "rejected"):
            raise ContractError("invalid_verdict")
        if (self.status == "accepted") != self.accepted:
            raise ContractError("invalid_verdict")
        object.__setattr__(
            self,
            "bad_fields",
            _check_text_tuple(self.bad_fields, "bad_fields"),
        )
        object.__setattr__(
            self,
            "diagnostics",
            _check_text_tuple(self.diagnostics, "diagnostics"),
        )
        if not isinstance(self.evidence_refs, tuple) or not all(
            isinstance(item, ArtifactRef) for item in self.evidence_refs
        ):
            raise ContractError("invalid_shape", "evidence_refs")
        if type(self.retryable) is not bool:
            raise ContractError("invalid_shape", "retryable")


@dataclass(frozen=True)
class RouteDecision:
    executor_kind: ExecutorKind
    executor_ref: str
    policy_id: str
    policy_version: str
    reason: str
    backend_ref: str | None = None
    fallback_ref: str | None = None

    def __post_init__(self):
        for name in (
            "executor_kind",
            "executor_ref",
            "policy_id",
            "policy_version",
            "reason",
        ):
            _check_text(getattr(self, name), name)
        if isinstance(self.backend_ref, str):
            _check_text(self.backend_ref, "backend_ref")
        if isinstance(self.fallback_ref, str):
            _check_text(self.fallback_ref, "fallback_ref")
        if self.executor_kind not in EXECUTION_KINDS:
            raise ContractError("invalid_shape", "executor_kind")
        if self.executor_kind == "llm":
            if not isinstance(self.backend_ref, str) or not self.backend_ref.strip():
                raise ContractError("invalid_backend_ref")
        else:
            if self.backend_ref is not None:
                raise ContractError("invalid_backend_ref")
        if self.fallback_ref is not None:
            raise ContractError("fallback_forbidden")


@dataclass(frozen=True)
class AcceptedOutput:
    task_id: str
    op_id: str
    revision: int
    value: J

    def __post_init__(self):
        _check_text(self.task_id, "task_id")
        _check_text(self.op_id, "op_id")
        if not _is_exact_int(self.revision):
            raise ContractError("invalid_shape", "revision")
        object.__setattr__(self, "value", freeze(self.value))


@dataclass(frozen=True)
class OpOutcome:
    status: OpStatus
    output: AcceptedOutput | None = None

    def __post_init__(self):
        _check_text(self.status, "status")
        if self.status not in OP_STATUSES:
            raise ContractError("invalid_outcome")
        if self.status == "accepted":
            if not isinstance(self.output, AcceptedOutput):
                raise ContractError("invalid_outcome")
        elif self.output is not None:
            raise ContractError("invalid_outcome")


@dataclass(frozen=True)
class TaskResult:
    task_id: str
    status: TaskStatus
    source: OutputRef
    revision: int | None
    value: J
    error: str | None = None

    def __post_init__(self):
        _check_text(self.task_id, "task_id")
        _check_text(self.status, "status")
        if self.status not in TASK_STATUSES:
            raise ContractError("invalid_shape", "status")
        if not isinstance(self.source, OutputRef):
            raise ContractError("invalid_shape", "source")
        if self.revision is not None and not _is_exact_int(self.revision):
            raise ContractError("invalid_shape", "revision")
        _check_optional_text(self.error, "error")
        object.__setattr__(self, "value", freeze(self.value))


@dataclass(frozen=True)
class Origin:
    source: OutputRef
    revision: int

    def __post_init__(self):
        if not isinstance(self.source, OutputRef):
            raise ContractError("invalid_shape", "source")
        if not _is_exact_int(self.revision):
            raise ContractError("invalid_shape", "revision")


@dataclass(frozen=True)
class ResolvedInputs:
    values: Obj
    provenance: Mapping[str, Origin]

    def __post_init__(self):
        if not isinstance(self.values, Mapping):
            raise ContractError("invalid_shape", "values")
        if not isinstance(self.provenance, Mapping):
            raise ContractError("invalid_shape", "provenance")
        copied = {}
        for key, origin in self.provenance.items():
            _check_key(key)
            if not isinstance(origin, Origin):
                raise ContractError("invalid_shape", "provenance")
            copied[key] = origin
        # values — композиция inputs и подставленных значений: до 2 * MAX_DEPTH.
        object.__setattr__(
            self,
            "values",
            freeze(self.values, max_depth=2 * MAX_DEPTH),
        )
        object.__setattr__(self, "provenance", MappingProxyType(copied))


@dataclass(frozen=True)
class PreparedInput:
    resolved: ResolvedInputs

    def __post_init__(self):
        if not isinstance(self.resolved, ResolvedInputs):
            raise ContractError("invalid_shape", "resolved")


@dataclass(frozen=True)
class ExecutionEnv:
    workspace_ref: str
    deadline_ns: int

    def __post_init__(self):
        _check_text(self.workspace_ref, "workspace_ref")
        if not _is_exact_int(self.deadline_ns):
            raise ContractError("invalid_shape", "deadline_ns")


@dataclass(frozen=True)
class StateView:
    task_id: str
    revision: int

    def __post_init__(self):
        _check_text(self.task_id, "task_id")
        if not _is_exact_int(self.revision):
            raise ContractError("invalid_shape", "revision")


class Planner(Protocol):
    def plan(self, task: TaskSpec) -> ExecutionPlan:
        ...


class Executor(Protocol):
    def execute(
        self,
        operation: Operation,
        prepared: PreparedInput,
        env: ExecutionEnv,
    ) -> ExecutionResult:
        ...


class Verifier(Protocol):
    def verify(
        self,
        operation: Operation,
        candidate: ExecutionResult,
        state: StateView,
    ) -> Verdict:
        ...


# --- Строгая JSON-граница ---------------------------------------------------


def _reject_duplicate_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise PlanError("duplicate_key")
        result[key] = value
    return result


def _parse_finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise PlanError("invalid_json")
    return value


def _reject_constant(text):
    raise PlanError("invalid_json")


def _escape_token(token):
    return token.replace("~", "~0").replace("/", "~1")


def _expect_json_str(value, path, op_id=None):
    if not isinstance(value, str):
        raise PlanError("invalid_shape", op_id=op_id, path=path)
    return value


def _limits_from_raw(raw, path, op_id=None):
    if not isinstance(raw, dict):
        raise PlanError("invalid_shape", op_id=op_id, path=path)
    allowed = {"deadline_ns", "max_calls"}
    for key in ("deadline_ns", "max_calls"):
        if key not in raw:
            raise PlanError("invalid_shape", op_id=op_id, path=path + "/" + key)
    for key in sorted(raw.keys()):
        if key not in allowed:
            raise PlanError("invalid_shape", op_id=op_id, path=path + "/" + key)
    for key in ("deadline_ns", "max_calls"):
        if not _is_exact_int(raw[key]):
            raise PlanError("invalid_shape", op_id=op_id, path=path + "/" + key)
    return Limits(deadline_ns=raw["deadline_ns"], max_calls=raw["max_calls"])


def _retry_from_raw(raw, path, op_id=None):
    if not isinstance(raw, dict):
        raise PlanError("invalid_shape", op_id=op_id, path=path)
    allowed = {"max_attempts"}
    for key in sorted(raw.keys()):
        if key not in allowed:
            raise PlanError("invalid_shape", op_id=op_id, path=path + "/" + key)
    max_attempts = 1
    if "max_attempts" in raw:
        if not _is_exact_int(raw["max_attempts"]):
            raise PlanError(
                "invalid_shape", op_id=op_id, path=path + "/max_attempts"
            )
        max_attempts = raw["max_attempts"]
    return RetryPolicy(max_attempts=max_attempts)


def _validate_ref_tree_raw(node, path, op_id, depth=0):
    if isinstance(node, (dict, list)):
        next_depth = depth + 1
        if next_depth > MAX_DEPTH:
            raise PlanError("invalid_shape", op_id=op_id, path=path)
        if isinstance(node, dict):
            if "$ref" in node:
                if depth == 0:
                    raise PlanError("invalid_ref", op_id=op_id, path=path)
                if next_depth + 1 > MAX_DEPTH:
                    raise PlanError(
                        "invalid_shape",
                        op_id=op_id,
                        path=path + "/$ref",
                    )
                if len(node) != 1:
                    raise PlanError("invalid_ref", op_id=op_id, path=path)
                inner = node["$ref"]
                if (
                    not isinstance(inner, dict)
                    or len(inner) != 2
                    or set(inner.keys()) != {"op_id", "pointer"}
                ):
                    raise PlanError("invalid_ref", op_id=op_id, path=path)
                if not isinstance(inner["op_id"], str) or not isinstance(
                    inner["pointer"], str
                ):
                    raise PlanError("invalid_ref", op_id=op_id, path=path)
                return
            for key in sorted(node.keys()):
                _validate_ref_tree_raw(
                    node[key],
                    path + "/" + _escape_token(key),
                    op_id,
                    next_depth,
                )
        else:
            for index, item in enumerate(node):
                _validate_ref_tree_raw(
                    item, path + "/" + str(index), op_id, next_depth
                )


def _input_types_from_raw(raw, path, op_id):
    if not isinstance(raw, dict):
        raise PlanError("invalid_shape", op_id=op_id, path=path)
    result = {}
    for key in sorted(raw.keys()):
        value = raw[key]
        if isinstance(value, str):
            result[key] = value
        elif isinstance(value, list):
            for item in value:
                if not isinstance(item, str):
                    raise PlanError(
                        "invalid_shape", op_id=op_id, path=path + "/" + _escape_token(key)
                    )
            result[key] = tuple(value)
        else:
            raise PlanError(
                "invalid_shape", op_id=op_id, path=path + "/" + _escape_token(key)
            )
    return result


def _str_tuple_from_raw(raw, path, op_id):
    if not isinstance(raw, list):
        raise PlanError("invalid_shape", op_id=op_id, path=path)
    for index, item in enumerate(raw):
        if not isinstance(item, str):
            raise PlanError(
                "invalid_shape", op_id=op_id, path=path + "/" + str(index)
            )
    return tuple(raw)


def _artifact_refs_from_raw(raw, path, op_id):
    if not isinstance(raw, list):
        raise PlanError("invalid_shape", op_id=op_id, path=path)
    result = []
    for index, item in enumerate(raw):
        item_path = path + "/" + str(index)
        if (
            not isinstance(item, dict)
            or len(item) != 1
            or "ref" not in item
            or not isinstance(item["ref"], str)
        ):
            raise PlanError("invalid_shape", op_id=op_id, path=item_path)
        result.append(ArtifactRef(ref=item["ref"]))
    return tuple(result)


def _operation_from_raw(raw, base):
    if not isinstance(raw, dict):
        raise PlanError("invalid_shape", path=base)
    raw_op_id = raw.get("op_id")
    op_id_hint = raw_op_id if isinstance(raw_op_id, str) else None
    required = (
        "op_id",
        "kind",
        "execution",
        "inputs",
        "input_types",
        "verifier_id",
        "limits",
        "effect",
    )
    optional = (
        "depends_on",
        "input_refs",
        "output_schema",
        "cacheable",
        "retry_policy",
    )
    for key in required:
        if key not in raw:
            raise PlanError(
                "invalid_shape", op_id=op_id_hint, path=base + "/" + key
            )
    allowed = set(required) | set(optional)
    for key in sorted(raw.keys()):
        if key not in allowed:
            raise PlanError(
                "invalid_shape", op_id=op_id_hint, path=base + "/" + key
            )
    op_id = _expect_json_str(raw["op_id"], base + "/op_id", op_id_hint)
    kind = _expect_json_str(raw["kind"], base + "/kind", op_id)
    execution = _expect_json_str(raw["execution"], base + "/execution", op_id)
    inputs = raw["inputs"]
    if not isinstance(inputs, dict):
        raise PlanError("invalid_shape", op_id=op_id, path=base + "/inputs")
    if "$ref" in inputs:
        raise PlanError("invalid_ref", op_id=op_id, path=base + "/inputs")
    _validate_ref_tree_raw(inputs, base + "/inputs", op_id)
    input_types = _input_types_from_raw(
        raw["input_types"], base + "/input_types", op_id
    )
    verifier_id = _expect_json_str(
        raw["verifier_id"], base + "/verifier_id", op_id
    )
    limits = _limits_from_raw(raw["limits"], base + "/limits", op_id)
    effect = _expect_json_str(raw["effect"], base + "/effect", op_id)
    depends_on = _str_tuple_from_raw(
        raw.get("depends_on", []), base + "/depends_on", op_id
    )
    input_refs = _artifact_refs_from_raw(
        raw.get("input_refs", []), base + "/input_refs", op_id
    )
    output_schema = raw.get("output_schema", None)
    if output_schema is not None and not isinstance(output_schema, dict):
        raise PlanError(
            "invalid_shape", op_id=op_id, path=base + "/output_schema"
        )
    cacheable = raw.get("cacheable", False)
    if type(cacheable) is not bool:
        raise PlanError(
            "invalid_shape", op_id=op_id, path=base + "/cacheable"
        )
    retry_policy = _retry_from_raw(
        raw.get("retry_policy", {}), base + "/retry_policy", op_id
    )
    try:
        return Operation(
            op_id=op_id,
            kind=kind,
            execution=execution,
            inputs=inputs,
            input_types=input_types,
            verifier_id=verifier_id,
            limits=limits,
            effect=effect,
            depends_on=depends_on,
            input_refs=input_refs,
            output_schema=output_schema,
            cacheable=cacheable,
            retry_policy=retry_policy,
        )
    except ContractError:
        raise PlanError("invalid_shape", op_id=op_id, path=base) from None


def _result_ref_from_raw(raw, path):
    if not isinstance(raw, dict) or len(raw) != 1 or "$ref" not in raw:
        raise PlanError("invalid_ref", path=path)
    inner = raw["$ref"]
    if (
        not isinstance(inner, dict)
        or len(inner) != 2
        or set(inner.keys()) != {"op_id", "pointer"}
    ):
        raise PlanError("invalid_ref", path=path)
    if not isinstance(inner["op_id"], str) or not isinstance(
        inner["pointer"], str
    ):
        raise PlanError("invalid_ref", path=path)
    return OutputRef(op_id=inner["op_id"], pointer=inner["pointer"])


def _validate_json_tree(root):
    stack = [root]
    while stack:
        node = stack.pop()
        if type(node) is str:
            try:
                node.encode("utf-8")
            except UnicodeEncodeError:
                raise PlanError("invalid_json") from None
        elif isinstance(node, dict):
            for key, value in node.items():
                if type(key) is not str:
                    raise PlanError("invalid_shape")
                try:
                    key.encode("utf-8")
                except UnicodeEncodeError:
                    raise PlanError("invalid_json") from None
                stack.append(value)
        elif isinstance(node, list):
            stack.extend(node)


def task_from_json(text: str) -> TaskSpec:
    """Строгое декодирование TaskSpec из JSON (фаза 1, без семантики плана)."""
    if not isinstance(text, str):
        raise PlanError("invalid_json")
    try:
        root = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_float=_parse_finite_float,
            parse_constant=_reject_constant,
        )
    except PlanError:
        raise
    except RecursionError:
        raise PlanError("invalid_shape") from None
    except (ValueError, TypeError):
        raise PlanError("invalid_json") from None
    if not isinstance(root, dict):
        raise PlanError("invalid_json")
    _validate_json_tree(root)
    if "schema_version" not in root:
        raise PlanError("invalid_shape", path="/schema_version")
    version = root["schema_version"]
    if isinstance(version, (dict, list)):
        raise PlanError("invalid_shape", path="/schema_version")
    if not _is_exact_int(version) or version != SCHEMA_VERSION:
        raise PlanError("unsupported_version", path="/schema_version")
    required = (
        "schema_version",
        "task_id",
        "goal",
        "operations",
        "workspace_ref",
        "limits",
        "result_ref",
    )
    optional = ("metadata",)
    for key in required:
        if key not in root:
            raise PlanError("invalid_shape", path="/" + key)
    allowed = set(required) | set(optional)
    for key in sorted(root.keys()):
        if key not in allowed:
            raise PlanError("invalid_shape", path="/" + key)
    task_id = _expect_json_str(root["task_id"], "/task_id")
    goal = _expect_json_str(root["goal"], "/goal")
    raw_operations = root["operations"]
    if not isinstance(raw_operations, list):
        raise PlanError("invalid_shape", path="/operations")
    operations = []
    for index, raw_operation in enumerate(raw_operations):
        operations.append(
            _operation_from_raw(raw_operation, "/operations/" + str(index))
        )
    workspace_ref = _expect_json_str(root["workspace_ref"], "/workspace_ref")
    limits = _limits_from_raw(root["limits"], "/limits")
    result_ref = _result_ref_from_raw(root["result_ref"], "/result_ref")
    metadata = root.get("metadata", {})
    if not isinstance(metadata, dict):
        raise PlanError("invalid_shape", path="/metadata")
    try:
        return TaskSpec(
            schema_version=SCHEMA_VERSION,
            task_id=task_id,
            goal=goal,
            operations=tuple(operations),
            workspace_ref=workspace_ref,
            limits=limits,
            result_ref=result_ref,
            metadata=metadata,
        )
    except ContractError:
        raise PlanError("invalid_shape") from None
