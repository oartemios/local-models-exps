"""Небольшие конструкторы для тестов harness."""

from harness import Limits, Operation, OutputRef, RetryPolicy, TaskSpec


def make_operation(op_id="a", **overrides):
    fields = dict(
        op_id=op_id,
        kind="extract",
        execution="llm",
        inputs={},
        input_types={},
        verifier_id="verifier.v1",
        limits=Limits(deadline_ns=1_000_000, max_calls=1),
        effect="pure",
        depends_on=(),
        input_refs=(),
        output_schema=None,
        cacheable=False,
        retry_policy=RetryPolicy(),
    )
    fields.update(overrides)
    return Operation(**fields)


def make_task(operations, result_ref=None, **overrides):
    operations = tuple(operations)
    if result_ref is None:
        if operations:
            result_ref = OutputRef(op_id=operations[-1].op_id, pointer="")
        else:
            result_ref = OutputRef(op_id="missing", pointer="")
    fields = dict(
        schema_version=1,
        task_id="task-1",
        goal="goal",
        operations=operations,
        workspace_ref="workspace-1",
        limits=Limits(deadline_ns=10_000_000, max_calls=10),
        result_ref=result_ref,
        metadata={},
    )
    fields.update(overrides)
    return TaskSpec(**fields)


def minimal_task_dict():
    return {
        "schema_version": 1,
        "task_id": "task-1",
        "goal": "goal",
        "workspace_ref": "workspace-1",
        "result_ref": {"$ref": {"op_id": "a", "pointer": ""}},
        "operations": [
            {
                "op_id": "a",
                "kind": "context",
                "execution": "code",
                "inputs": {},
                "input_types": {},
                "verifier_id": "verifier.v1",
                "effect": "pure",
                "limits": {"deadline_ns": 1000, "max_calls": 1},
            }
        ],
        "limits": {"deadline_ns": 10000, "max_calls": 2},
    }
