"""JSON Pointer, разрешение входов и проекции принятых результатов."""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType

from .contracts import (
    AcceptedOutput,
    ContractError,
    ExecutionPlan,
    ExecutionResult,
    InputError,
    OP_STATUSES,
    OpOutcome,
    Origin,
    OutputRef,
    ResolvedInputs,
    TaskResult,
    Verdict,
    _check_text,
)


def _escape_token(token):
    return token.replace("~", "~0").replace("/", "~1")


def validate_pointer(pointer: str) -> None:
    """Проверить синтаксис RFC 6901 без URI-фрагментов и percent-decoding."""
    if not isinstance(pointer, str):
        raise InputError("invalid_pointer", path="")
    if pointer == "":
        return
    if pointer[0] != "/":
        raise InputError("invalid_pointer", path=pointer)
    for token in pointer[1:].split("/"):
        index = 0
        while index < len(token):
            if token[index] == "~":
                if index + 1 >= len(token) or token[index + 1] not in ("0", "1"):
                    raise InputError("invalid_pointer", path=pointer)
                index += 2
            else:
                index += 1


def _decode_tokens(pointer):
    validate_pointer(pointer)
    if pointer == "":
        return []
    raw_tokens = pointer[1:].split("/")
    return [token.replace("~1", "/").replace("~0", "~") for token in raw_tokens]


def _is_array_index(token):
    if token == "0":
        return True
    if not token or token[0] not in "123456789":
        return False
    for char in token[1:]:
        if char not in "0123456789":
            return False
    return True


def read_pointer(value, pointer: str):
    """Прочитать значение по строгому RFC 6901 pointer из зафиксированного JSON."""
    tokens = _decode_tokens(pointer)
    current = value
    for token in tokens:
        if isinstance(current, Mapping):
            if token in current:
                current = current[token]
            else:
                raise InputError("missing_path", path=pointer)
        elif isinstance(current, (tuple, list)):
            if not _is_array_index(token):
                raise InputError("invalid_index", path=pointer)
            if len(token) > len(str(len(current))):
                raise InputError("missing_path", path=pointer)
            index = int(token)
            if index >= len(current):
                raise InputError("missing_path", path=pointer)
            current = current[index]
        else:
            raise InputError("missing_path", path=pointer)
    return current


def _ref_parts(node):
    if not isinstance(node, Mapping) or "$ref" not in node:
        return None
    inner = node["$ref"]
    if (
        len(node) != 1
        or not isinstance(inner, Mapping)
        or len(inner) != 2
        or set(inner.keys()) != {"op_id", "pointer"}
        or not isinstance(inner["op_id"], str)
        or not isinstance(inner["pointer"], str)
    ):
        return False
    return inner["op_id"], inner["pointer"]


def _check_outcomes(plan, outcomes, exc_type, consumer_op_id=None):
    def fail():
        if exc_type is InputError:
            raise InputError("invalid_outcome", op_id=consumer_op_id)
        raise ContractError("invalid_outcome")

    if not isinstance(outcomes, Mapping):
        fail()
    plan_op_ids = {op.op_id for op in plan.task.operations}
    keys = list(outcomes.keys())
    for key in keys:
        if not isinstance(key, str):
            fail()
    for key in sorted(keys):
        if key not in plan_op_ids:
            fail()
        entry = outcomes[key]
        if not isinstance(entry, OpOutcome):
            fail()
        if not isinstance(entry.status, str) or entry.status not in OP_STATUSES:
            fail()
        if entry.status == "accepted":
            if not isinstance(entry.output, AcceptedOutput):
                fail()
        elif entry.output is not None:
            fail()
        output = entry.output
        if output is not None:
            if not isinstance(output, AcceptedOutput):
                fail()
            if output.task_id != plan.task.task_id:
                fail()
            if output.op_id != key:
                fail()
            if type(output.revision) is not int or output.revision <= 0:
                fail()


def resolve_inputs(plan: ExecutionPlan, op_id: str, outcomes) -> ResolvedInputs:
    """Разрешить входы операции из проверенного плана и карты исходов.

    Каждый отдельный контракт ограничен MAX_DEPTH; композиция inputs и
    подставленных значений допускает до 2 * MAX_DEPTH. Свыше предела
    фиксация ResolvedInputs даёт ContractError("invalid_shape", "depth_limit").
    """
    consumer = op_id
    if not isinstance(plan, ExecutionPlan):
        raise InputError("unknown_operation", op_id=op_id)
    operations = {op.op_id: op for op in plan.task.operations}
    if op_id not in operations:
        raise InputError("unknown_operation", op_id=op_id)
    operation = operations[op_id]
    if "$ref" in operation.inputs:
        raise InputError("invalid_ref", op_id=consumer, path="")
    _check_outcomes(plan, outcomes, InputError, consumer_op_id=consumer)

    # Готовность всех depends_on в порядке объявления.
    for dependency in operation.depends_on:
        entry = outcomes.get(dependency) if dependency in outcomes else None
        ref = OutputRef(op_id=dependency, pointer="")
        if entry is None or entry.status == "pending":
            raise InputError(
                "source_pending", op_id=consumer, path="", source=ref
            )
        if entry.status == "accepted":
            continue
        if entry.status in ("rejected", "failed", "blocked", "skipped"):
            raise InputError(
                "source_" + entry.status, op_id=consumer, path="", source=ref
            )
        raise InputError("invalid_outcome", op_id=consumer, source=ref)

    provenance = {}
    resolved_fields = {}
    top_sources = {}

    def resolve_node(node, loc):
        ref = _ref_parts(node)
        if ref is False:
            raise InputError("invalid_ref", op_id=consumer, path=loc)
        if ref is not None:
            source_op_id, pointer = ref
            source_ref = OutputRef(op_id=source_op_id, pointer=pointer)
            if source_op_id not in operations:
                raise InputError(
                    "unknown_operation",
                    op_id=consumer,
                    path=loc,
                    source=source_ref,
                )
            entry = outcomes.get(source_op_id) if source_op_id in outcomes else None
            if entry is None or entry.status == "pending":
                raise InputError(
                    "source_pending",
                    op_id=consumer,
                    path=loc,
                    source=source_ref,
                )
            if entry.status != "accepted":
                if entry.status in ("rejected", "failed", "blocked", "skipped"):
                    raise InputError(
                        "source_" + entry.status,
                        op_id=consumer,
                        path=loc,
                        source=source_ref,
                    )
                raise InputError(
                    "invalid_outcome",
                    op_id=consumer,
                    path=loc,
                    source=source_ref,
                )
            output = entry.output
            if not isinstance(output, AcceptedOutput):
                raise InputError(
                    "invalid_outcome",
                    op_id=consumer,
                    path=loc,
                    source=source_ref,
                )
            try:
                selected = read_pointer(output.value, pointer)
            except InputError as exc:
                raise InputError(
                    exc.code,
                    op_id=consumer,
                    path=exc.path,
                    source=source_ref,
                ) from None
            provenance[loc] = Origin(source=source_ref, revision=output.revision)
            return selected
        if isinstance(node, Mapping):
            copied = {}
            for key in sorted(node.keys()):
                copied[key] = resolve_node(
                    node[key], loc + "/" + _escape_token(key)
                )
            return MappingProxyType(copied)
        if isinstance(node, (tuple, list)):
            return tuple(
                resolve_node(item, loc + "/" + str(index))
                for index, item in enumerate(node)
            )
        return node

    for key in sorted(operation.inputs.keys()):
        loc = "/" + _escape_token(key)
        node = operation.inputs[key]
        parts = _ref_parts(node)
        if parts:
            top_sources[key] = OutputRef(op_id=parts[0], pointer=parts[1])
        resolved_fields[key] = resolve_node(node, loc)

    # Проверка типов верхних полей после всех подстановок.
    for key in sorted(operation.inputs.keys()):
        path = "/" + _escape_token(key)
        if key not in operation.input_types:
            raise InputError(
                "type_mismatch",
                op_id=consumer,
                path=path,
                source=top_sources.get(key),
            )
        spec = operation.input_types[key]
        if not _matches_type(resolved_fields[key], spec):
            raise InputError(
                "type_mismatch",
                op_id=consumer,
                path=path,
                source=top_sources.get(key),
            )

    return ResolvedInputs(values=resolved_fields, provenance=provenance)


def _matches_type(value, spec):
    if isinstance(spec, str):
        names = (spec,)
    elif isinstance(spec, (tuple, list)):
        names = spec
    else:
        return False
    for name in names:
        if _matches_type_name(value, name):
            return True
    return False


def _matches_type_name(value, name):
    if name == "null":
        return value is None
    if name == "boolean":
        return type(value) is bool
    if name == "object":
        return isinstance(value, Mapping)
    if name == "array":
        return isinstance(value, tuple)
    if name == "string":
        return type(value) is str
    if name == "integer":
        return type(value) is int
    if name == "number":
        if type(value) is int:
            return True
        if type(value) is float:
            return math.isfinite(value)
        return False
    return False


def accept_output(
    task_id, op_id, revision, candidate: ExecutionResult, verdict: Verdict
) -> AcceptedOutput:
    """Опубликовать принятый результат только при completed и вердикте accepted."""
    if not isinstance(candidate, ExecutionResult):
        raise ContractError("invalid_shape", "candidate")
    if not isinstance(verdict, Verdict):
        raise ContractError("invalid_shape", "verdict")
    if not (
        candidate.status == "completed"
        and verdict.accepted is True
        and verdict.status == "accepted"
    ):
        raise ContractError("not_accepted")
    _check_text(task_id, "task_id")
    _check_text(op_id, "op_id")
    if not task_id.strip():
        raise ContractError("invalid_outcome")
    if not op_id.strip():
        raise ContractError("invalid_outcome")
    if type(revision) is not int or revision <= 0:
        raise ContractError("invalid_outcome")
    return AcceptedOutput(
        task_id=task_id, op_id=op_id, revision=revision, value=candidate.value
    )


def build_task_result(plan: ExecutionPlan, outcomes) -> TaskResult:
    """Чистая проекция итога задачи из полной карты исходов."""
    if not isinstance(plan, ExecutionPlan):
        raise ContractError("invalid_shape", "plan")
    task = plan.task
    _check_outcomes(plan, outcomes, ContractError)
    for operation in task.operations:
        entry = outcomes.get(operation.op_id) if operation.op_id in outcomes else None
        if entry is None or entry.status == "pending":
            raise ContractError("incomplete_task")
    source = task.result_ref
    entry = outcomes.get(source.op_id) if source.op_id in outcomes else None
    if entry is None or entry.status == "pending":
        raise ContractError("incomplete_task")
    if entry.status == "accepted":
        output = entry.output
        if not isinstance(output, AcceptedOutput):
            raise ContractError("invalid_outcome")
        try:
            selected = read_pointer(output.value, source.pointer)
        except InputError as exc:
            return TaskResult(
                task_id=task.task_id,
                status="failed",
                source=source,
                revision=output.revision,
                value=None,
                error=exc.code,
            )
        return TaskResult(
            task_id=task.task_id,
            status="ready",
            source=source,
            revision=output.revision,
            value=selected,
            error=None,
        )
    return TaskResult(
        task_id=task.task_id,
        status=entry.status,
        source=source,
        revision=None,
        value=None,
        error="source_" + entry.status,
    )


__all__ = [
    "validate_pointer",
    "read_pointer",
    "resolve_inputs",
    "accept_output",
    "build_task_result",
]
