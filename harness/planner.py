"""Статический планировщик: проверка публичного плана до исполнения."""

from __future__ import annotations

from collections.abc import Mapping

from .contracts import (
    ArtifactRef,
    ExecutionPlan,
    Limits,
    MAX_DEPTH,
    Operation,
    OutputRef,
    PlanError,
    Planner,
    RetryPolicy,
    SCHEMA_VERSION,
    TaskSpec,
    TYPE_NAMES,
)
from .refs import validate_pointer
from .contracts import InputError


def _escape_token(token):
    return token.replace("~", "~0").replace("/", "~1")


def _validate_ref_tree(node, op_id, base_path, depth=0):
    if isinstance(node, Mapping):
        next_depth = depth + 1
        if next_depth > MAX_DEPTH:
            raise PlanError("invalid_shape", op_id=op_id, path=base_path)
        if "$ref" in node:
            if depth == 0:
                raise PlanError("invalid_ref", op_id=op_id, path=base_path)
            if next_depth + 1 > MAX_DEPTH:
                raise PlanError(
                    "invalid_shape",
                    op_id=op_id,
                    path=base_path + "/$ref",
                )
            if len(node) != 1:
                raise PlanError("invalid_ref", op_id=op_id, path=base_path)
            inner = node["$ref"]
            if (
                not isinstance(inner, Mapping)
                or len(inner) != 2
                or set(inner.keys()) != {"op_id", "pointer"}
            ):
                raise PlanError("invalid_ref", op_id=op_id, path=base_path)
            if not isinstance(inner["op_id"], str) or not isinstance(
                inner["pointer"], str
            ):
                raise PlanError("invalid_ref", op_id=op_id, path=base_path)
            return
        for key in sorted(node.keys()):
            _validate_ref_tree(
                node[key],
                op_id,
                base_path + "/" + _escape_token(key),
                next_depth,
            )
    elif isinstance(node, tuple):
        next_depth = depth + 1
        if next_depth > MAX_DEPTH:
            raise PlanError("invalid_shape", op_id=op_id, path=base_path)
        for index, item in enumerate(node):
            _validate_ref_tree(
                item, op_id, base_path + "/" + str(index), next_depth
            )


def _iter_refs(node, loc, depth=0):
    if isinstance(node, Mapping):
        next_depth = depth + 1
        if next_depth > MAX_DEPTH:
            raise PlanError("invalid_shape", path=loc)
        if "$ref" in node:
            if depth == 0:
                raise PlanError("invalid_ref", path=loc)
            if next_depth + 1 > MAX_DEPTH:
                raise PlanError("invalid_shape", path=loc + "/$ref")
            inner = node["$ref"]
            yield inner["op_id"], inner["pointer"], loc
            return
        for key in sorted(node.keys()):
            yield from _iter_refs(
                node[key], loc + "/" + _escape_token(key), next_depth
            )
    elif isinstance(node, tuple):
        next_depth = depth + 1
        if next_depth > MAX_DEPTH:
            raise PlanError("invalid_shape", path=loc)
        for index, item in enumerate(node):
            yield from _iter_refs(
                item, loc + "/" + str(index), next_depth
            )


def _valid_type_spec(spec):
    if isinstance(spec, str):
        return spec in TYPE_NAMES
    if isinstance(spec, tuple):
        if not spec:
            return False
        if not all(isinstance(item, str) and item in TYPE_NAMES for item in spec):
            return False
        return len(set(spec)) == len(spec)
    return False


def _check_task_shape(task):
    if not isinstance(task, TaskSpec):
        raise PlanError("invalid_shape")
    if type(task.schema_version) is not int:
        raise PlanError("invalid_shape", path="schema_version")
    if task.schema_version != SCHEMA_VERSION:
        raise PlanError("unsupported_version", path="schema_version")
    for name in ("task_id", "goal", "workspace_ref"):
        if not isinstance(getattr(task, name), str):
            raise PlanError("invalid_shape", path=name)
    if not isinstance(task.limits, Limits):
        raise PlanError("invalid_shape", path="limits")
    if type(task.limits.deadline_ns) is not int or type(task.limits.max_calls) is not int:
        raise PlanError("invalid_shape", path="limits")
    if not isinstance(task.result_ref, OutputRef):
        raise PlanError("invalid_shape", path="result_ref")
    if not isinstance(task.metadata, Mapping):
        raise PlanError("invalid_shape", path="metadata")
    if not isinstance(task.operations, tuple):
        raise PlanError("invalid_shape", path="operations")
    for index, op in enumerate(task.operations):
        base = "operations/" + str(index)
        if not isinstance(op, Operation):
            raise PlanError("invalid_shape", path=base)
        op_hint = op.op_id if isinstance(op.op_id, str) else None
        for name in ("op_id", "kind", "execution", "effect", "verifier_id"):
            if not isinstance(getattr(op, name), str):
                raise PlanError("invalid_shape", op_id=op_hint, path=name)
        if not isinstance(op.inputs, Mapping):
            raise PlanError("invalid_shape", op_id=op_hint, path="inputs")
        if "$ref" in op.inputs:
            raise PlanError(
                "invalid_ref", op_id=op_hint, path=base + "/inputs"
            )
        if not isinstance(op.input_types, Mapping):
            raise PlanError("invalid_shape", op_id=op_hint, path="input_types")
        if op.output_schema is not None and not isinstance(op.output_schema, Mapping):
            raise PlanError("invalid_shape", op_id=op_hint, path="output_schema")
        if not isinstance(op.depends_on, tuple) or not all(
            isinstance(item, str) for item in op.depends_on
        ):
            raise PlanError("invalid_shape", op_id=op_hint, path="depends_on")
        if not isinstance(op.input_refs, tuple) or not all(
            isinstance(item, ArtifactRef) for item in op.input_refs
        ):
            raise PlanError("invalid_shape", op_id=op_hint, path="input_refs")
        if not isinstance(op.limits, Limits):
            raise PlanError("invalid_shape", op_id=op_hint, path="limits")
        if type(op.limits.deadline_ns) is not int or type(op.limits.max_calls) is not int:
            raise PlanError("invalid_shape", op_id=op_hint, path="limits")
        if not isinstance(op.retry_policy, RetryPolicy):
            raise PlanError("invalid_shape", op_id=op_hint, path="retry_policy")
        if type(op.retry_policy.max_attempts) is not int:
            raise PlanError(
                "invalid_shape", op_id=op_hint, path="retry_policy"
            )
        if not isinstance(op.cacheable, bool):
            raise PlanError("invalid_shape", op_id=op_hint, path="cacheable")
        _validate_ref_tree(op.inputs, op_hint, base + "/inputs")


class StaticPlanner:
    """Сохраняет порядок операций и отклоняет первый дефект плана."""

    def plan(self, task: TaskSpec) -> ExecutionPlan:
        _check_task_shape(task)

        # Фаза 2: задача и индекс op_id.
        for name in ("task_id", "goal", "workspace_ref"):
            if not getattr(task, name).strip():
                raise PlanError("invalid_task", path=name)
        if not task.operations:
            raise PlanError("empty_plan")
        if task.limits.deadline_ns <= 0:
            raise PlanError("invalid_limits", path="limits.deadline_ns")
        if task.limits.max_calls <= 0:
            raise PlanError("invalid_limits", path="limits.max_calls")
        index_by_id = {}
        for index, op in enumerate(task.operations):
            if not op.op_id.strip():
                raise PlanError(
                    "invalid_op_id", path="operations/" + str(index) + "/op_id"
                )
            if op.op_id in index_by_id:
                raise PlanError(
                    "duplicate_op_id",
                    op_id=op.op_id,
                    path="operations/" + str(index) + "/op_id",
                )
            index_by_id[op.op_id] = index

        # Фаза 3: инварианты операций.
        for op in task.operations:
            if not op.kind.strip():
                raise PlanError("invalid_kind", op_id=op.op_id, path="kind")
            if op.execution not in ("code", "tool", "llm"):
                raise PlanError(
                    "invalid_execution", op_id=op.op_id, path="execution"
                )
            if op.effect not in ("pure", "read", "write", "external"):
                raise PlanError("invalid_effect", op_id=op.op_id, path="effect")
            if op.effect in ("write", "external"):
                raise PlanError(
                    "effect_forbidden", op_id=op.op_id, path="effect"
                )
            if not op.verifier_id.strip():
                raise PlanError(
                    "invalid_verifier", op_id=op.op_id, path="verifier_id"
                )
            if op.limits.deadline_ns <= 0:
                raise PlanError(
                    "invalid_limits",
                    op_id=op.op_id,
                    path="limits.deadline_ns",
                )
            if op.limits.max_calls <= 0:
                raise PlanError(
                    "invalid_limits", op_id=op.op_id, path="limits.max_calls"
                )
            if op.retry_policy.max_attempts != 1:
                raise PlanError(
                    "invalid_retry",
                    op_id=op.op_id,
                    path="retry_policy.max_attempts",
                )
            if set(op.input_types.keys()) != set(op.inputs.keys()):
                raise PlanError(
                    "input_keys_mismatch", op_id=op.op_id, path="input_types"
                )
            for key in sorted(op.input_types.keys()):
                if not _valid_type_spec(op.input_types[key]):
                    raise PlanError(
                        "invalid_type_spec",
                        op_id=op.op_id,
                        path="input_types/" + key,
                    )
            seen_dependencies = set()
            for dependency in op.depends_on:
                if dependency in seen_dependencies:
                    raise PlanError(
                        "duplicate_dependency",
                        op_id=op.op_id,
                        path=dependency,
                    )
                seen_dependencies.add(dependency)

        # Фаза 4: объявленность целей и синтаксис pointer.
        for op in task.operations:
            for dependency in op.depends_on:
                if dependency not in index_by_id:
                    raise PlanError(
                        "unknown_dependency",
                        op_id=op.op_id,
                        path=dependency,
                    )
            for target, pointer, loc in _iter_refs(op.inputs, ""):
                if target not in index_by_id:
                    raise PlanError(
                        "unknown_operation", op_id=op.op_id, path=loc
                    )
                try:
                    validate_pointer(pointer)
                except InputError:
                    raise PlanError(
                        "invalid_pointer", op_id=op.op_id, path=pointer
                    ) from None
        if task.result_ref.op_id not in index_by_id:
            raise PlanError(
                "unknown_result_source", path=task.result_ref.op_id
            )
        try:
            validate_pointer(task.result_ref.pointer)
        except InputError:
            raise PlanError("invalid_pointer", path=task.result_ref.pointer) from None

        # Фаза 5: итеративный DFS-цикл раньше проверки порядка.
        colors = {op.op_id: 0 for op in task.operations}
        by_id = {op.op_id: op for op in task.operations}
        for op in task.operations:
            root = op.op_id
            if colors[root] != 0:
                continue
            colors[root] = 1
            stack = [(root, 0)]
            while stack:
                current, dep_index = stack[-1]
                dependencies = by_id[current].depends_on
                if dep_index >= len(dependencies):
                    colors[current] = 2
                    stack.pop()
                    continue
                dependency = dependencies[dep_index]
                stack[-1] = (current, dep_index + 1)
                color = colors[dependency]
                if color == 1:
                    raise PlanError(
                        "cycle", op_id=current, path=dependency
                    )
                if color == 0:
                    colors[dependency] = 1
                    stack.append((dependency, 0))
        for index, op in enumerate(task.operations):
            for dependency in op.depends_on:
                if index_by_id[dependency] > index:
                    raise PlanError(
                        "forward_dependency",
                        op_id=op.op_id,
                        path=dependency,
                    )

        # Фаза 6: входные ссылки только на прямых предшественников.
        for index, op in enumerate(task.operations):
            for target, pointer, loc in _iter_refs(op.inputs, ""):
                target_index = index_by_id[target]
                if target == op.op_id or target_index > index:
                    raise PlanError("forward_ref", op_id=op.op_id, path=loc)
                if target not in op.depends_on:
                    raise PlanError(
                        "not_predecessor", op_id=op.op_id, path=loc
                    )

        return ExecutionPlan(task=task)


__all__ = ["Planner", "StaticPlanner", "PlanError"]
