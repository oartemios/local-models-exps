import unittest
from collections.abc import Mapping

from harness import (
    ExecutionEnv,
    ExecutionResult,
    InputError,
    OpOutcome,
    Origin,
    OutputRef,
    PreparedInput,
    StaticPlanner,
    StateView,
    Verdict,
    accept_output,
    build_task_result,
    resolve_inputs,
    task_from_json,
)

MVP_TASK_JSON = """
{
  "schema_version": 1,
  "task_id": "kb-instruction-001",
  "goal": "Выбрать документ с поручением и извлечь поручение со сроком",
  "workspace_ref": "public-snapshot:kb-2026-12",
  "result_ref": {"$ref": {"op_id": "extract_instruction", "pointer": ""}},
  "operations": [
    {
      "op_id": "find_file",
      "kind": "context",
      "execution": "llm",
      "inputs": {
        "question": "В каком документе есть поручение со сроком?",
        "candidates": ["docs/a.md", "docs/b.md", "docs/c.md"]
      },
      "input_types": {"question": "string", "candidates": "array"},
      "depends_on": [],
      "output_schema": {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"]
      },
      "verifier_id": "public.file_in_manifest",
      "effect": "read",
      "cacheable": false,
      "limits": {"deadline_ns": 60000000000, "max_calls": 1}
    },
    {
      "op_id": "extract_instruction",
      "kind": "extract",
      "execution": "llm",
      "inputs": {
        "file": {"$ref": {"op_id": "find_file", "pointer": "/path"}},
        "fields": ["instruction", "deadline"]
      },
      "input_types": {"file": "string", "fields": "array"},
      "depends_on": ["find_file"],
      "output_schema": {
        "type": "object",
        "properties": {
          "instruction": {"type": "string"},
          "deadline": {"type": ["string", "null"]}
        },
        "required": ["instruction", "deadline"]
      },
      "verifier_id": "public.json_schema",
      "effect": "read",
      "cacheable": false,
      "limits": {"deadline_ns": 60000000000, "max_calls": 1}
    },
    {
      "op_id": "check_structure",
      "kind": "verify",
      "execution": "code",
      "inputs": {
        "candidate": {"$ref": {"op_id": "extract_instruction", "pointer": ""}}
      },
      "input_types": {"candidate": "object"},
      "depends_on": ["extract_instruction"],
      "verifier_id": "public.structure",
      "effect": "pure",
      "cacheable": false,
      "limits": {"deadline_ns": 5000000000, "max_calls": 1}
    }
  ],
  "limits": {"deadline_ns": 180000000000, "max_calls": 3}
}
"""


class StubExecutor:
    """Заглушка исполнителя: фиксирует вызов и возвращает заданный кандидат."""

    def __init__(self, value, kind="executor", validator=None):
        self.value = value
        self.kind = kind
        self.validator = validator
        self.calls = []

    def execute(self, operation, prepared, env):
        self.calls.append(
            {
                "operation": operation,
                "prepared": prepared,
                "env": env,
            }
        )
        if self.validator is not None:
            self.validator(prepared)
        return ExecutionResult(
            status="completed",
            value=self.value,
            executor_version=self.kind + "-stub-1",
        )


class FileInManifestVerifier:
    verifier_version = "verifier-file-1"

    def verify(self, operation, candidate, state):
        candidates = operation.inputs["candidates"]
        value = candidate.value
        path = value.get("path") if isinstance(value, Mapping) else None
        accepted = isinstance(path, str) and path in candidates
        return Verdict(
            accepted=accepted,
            status="accepted" if accepted else "rejected",
            verifier_version=self.verifier_version,
            bad_fields=() if accepted else ("path",),
            diagnostics=("ok",) if accepted else ("path_not_in_manifest",),
        )


class JsonSchemaVerifier:
    verifier_version = "verifier-json-1"

    def verify(self, operation, candidate, state):
        value = candidate.value
        ok = (
            isinstance(value, Mapping)
            and isinstance(value.get("instruction"), str)
            and (
                value.get("deadline") is None
                or isinstance(value.get("deadline"), str)
            )
            and "deadline" in value
        )
        return Verdict(
            accepted=ok,
            status="accepted" if ok else "rejected",
            verifier_version=self.verifier_version,
            diagnostics=("ok",) if ok else ("schema_mismatch",),
        )


class StructureVerifier:
    verifier_version = "verifier-structure-1"

    def verify(self, operation, candidate, state):
        ok = candidate.value is True
        return Verdict(
            accepted=ok,
            status="accepted" if ok else "rejected",
            verifier_version=self.verifier_version,
            diagnostics=("ok",) if ok else ("structure_invalid",),
        )


def test_driver(plan, executors, verifiers):
    """Тестовый последовательный драйвер W1 (не production Runtime).

    Deadline в ExecutionEnv здесь условная длительность, а не абсолютный
    monotonic deadline; драйвер не проверяет бюджеты и не является Runtime.
    """
    outcomes = {}
    revision = 0
    for operation in plan.task.operations:
        try:
            resolved = resolve_inputs(plan, operation.op_id, outcomes)
        except InputError as exc:
            if exc.code == "source_pending":
                raise AssertionError(
                    "source_pending must not be treated as blocked"
                ) from exc
            if exc.code in (
                "source_rejected",
                "source_failed",
                "source_blocked",
                "source_skipped",
            ):
                outcomes[operation.op_id] = OpOutcome("blocked")
                continue
            raise
        prepared = PreparedInput(resolved=resolved)
        # Условный срок-длительность для заглушки; бюджеты драйвер не ведёт.
        env = ExecutionEnv(
            workspace_ref=plan.task.workspace_ref,
            deadline_ns=plan.task.limits.deadline_ns,
        )
        candidate = executors[operation.op_id].execute(operation, prepared, env)
        if candidate.status != "completed":
            outcomes[operation.op_id] = OpOutcome("failed")
            continue
        verdict = verifiers[operation.verifier_id].verify(
            operation,
            candidate,
            StateView(task_id=plan.task.task_id, revision=revision),
        )
        if verdict.accepted:
            revision += 1
            output = accept_output(
                plan.task.task_id,
                operation.op_id,
                revision,
                candidate,
                verdict,
            )
            outcomes[operation.op_id] = OpOutcome("accepted", output)
        else:
            outcomes[operation.op_id] = OpOutcome("rejected")
    return outcomes, revision


def build_flow(extraction_value=None, find_path="docs/b.md"):
    plan = StaticPlanner().plan(task_from_json(MVP_TASK_JSON))
    extraction_value = extraction_value or {
        "instruction": "Подготовить отчёт по проекту",
        "deadline": None,
    }

    def check_candidate(prepared):
        candidate = prepared.resolved.values["candidate"]
        assert isinstance(candidate, Mapping)
        assert "instruction" in candidate and "deadline" in candidate

    find_executor = StubExecutor(
        {"path": find_path, "reason": "в документе есть поручение"},
        kind="find",
    )
    extract_executor = StubExecutor(extraction_value, kind="extract")
    check_executor = StubExecutor(
        True, kind="check", validator=check_candidate
    )
    executors = {
        "find_file": find_executor,
        "extract_instruction": extract_executor,
        "check_structure": check_executor,
    }
    verifier_classes = {
        "public.file_in_manifest": FileInManifestVerifier,
        "public.json_schema": JsonSchemaVerifier,
        "public.structure": StructureVerifier,
    }
    verifiers = {
        operation.verifier_id: verifier_classes[operation.verifier_id]()
        for operation in plan.task.operations
    }
    return (
        plan,
        executors,
        verifiers,
        find_executor,
        extract_executor,
        check_executor,
        extraction_value,
    )


class ExternalCheckerStub:
    """Внешний checker стенда: односторонне читает TaskResult.value."""

    def __init__(self):
        self.received = None
        self.ok = None

    def check(self, task_result):
        self.received = task_result.value
        self.ok = (
            isinstance(self.received, Mapping)
            and "instruction" in self.received
            and "deadline" in self.received
            and not isinstance(self.received, bool)
        )
        return self.ok


class AlwaysVerdictVerifier:
    def __init__(self, accepted):
        self.accepted = accepted

    def verify(self, operation, candidate, state):
        return Verdict(
            accepted=self.accepted,
            status="accepted" if self.accepted else "rejected",
            verifier_version="verifier-test-1",
        )


class MvpEndToEndTests(unittest.TestCase):
    def test_independent_rejected_branch_does_not_block_other(self):
        from harness import Limits, StaticPlanner
        from harness.tests.helpers import make_operation, make_task

        a = make_operation(
            "a",
            execution="code",
            verifier_id="public.reject",
            effect="pure",
            limits=Limits(1000, 1),
        )
        b = make_operation(
            "b",
            execution="code",
            verifier_id="public.accept",
            effect="pure",
            limits=Limits(1000, 1),
        )
        task = make_task(
            [a, b],
            result_ref=OutputRef("b", ""),
            limits=Limits(10000, 2),
        )
        plan = StaticPlanner().plan(task)
        executors = {
            "a": StubExecutor("a-value", kind="a"),
            "b": StubExecutor("b-value", kind="b"),
        }
        verifiers = {
            "public.reject": AlwaysVerdictVerifier(False),
            "public.accept": AlwaysVerdictVerifier(True),
        }
        outcomes, revision = test_driver(plan, executors, verifiers)
        self.assertEqual(len(executors["a"].calls), 1)
        self.assertEqual(len(executors["b"].calls), 1)
        self.assertEqual(outcomes["a"].status, "rejected")
        self.assertEqual(outcomes["b"].status, "accepted")
        self.assertEqual(revision, 1)
        result = build_task_result(plan, outcomes)
        self.assertEqual(result.status, "ready")
        self.assertEqual(result.value, "b-value")
        self.assertEqual(result.revision, 1)
        self.assertEqual(result.source, OutputRef("b", ""))
        self.assertIsNone(result.error)

    def test_plan_and_happy_path_end_to_end(self):
        (
            plan,
            executors,
            verifiers,
            find_executor,
            extract_executor,
            check_executor,
            extraction_value,
        ) = build_flow()
        self.assertEqual(
            [op.op_id for op in plan.task.operations],
            ["find_file", "extract_instruction", "check_structure"],
        )
        self.assertEqual(
            plan.task.result_ref,
            OutputRef(op_id="extract_instruction", pointer=""),
        )
        outcomes, revision = test_driver(plan, executors, verifiers)
        self.assertEqual(revision, 3)
        self.assertEqual(len(find_executor.calls), 1)
        self.assertEqual(len(extract_executor.calls), 1)
        self.assertEqual(len(check_executor.calls), 1)
        for op_id in ("find_file", "extract_instruction", "check_structure"):
            self.assertEqual(outcomes[op_id].status, "accepted")
        self.assertEqual(outcomes["find_file"].output.revision, 1)
        self.assertEqual(outcomes["extract_instruction"].output.revision, 2)
        self.assertEqual(outcomes["check_structure"].output.revision, 3)

        extract_prepared = extract_executor.calls[0]["prepared"]
        self.assertEqual(
            extract_prepared.resolved.values["file"], "docs/b.md"
        )
        self.assertEqual(
            extract_prepared.resolved.values["fields"],
            ("instruction", "deadline"),
        )
        self.assertEqual(
            extract_prepared.resolved.provenance["/file"],
            Origin(OutputRef("find_file", "/path"), 1),
        )

        # Кодовая проверка получила извлечение как объект, а не булев ответ.
        check_prepared = check_executor.calls[0]["prepared"]
        candidate = check_prepared.resolved.values["candidate"]
        self.assertIsInstance(candidate, Mapping)
        self.assertEqual(
            candidate,
            extraction_value,
        )
        self.assertIsNot(candidate, True)
        self.assertEqual(
            check_prepared.resolved.provenance["/candidate"],
            Origin(OutputRef("extract_instruction", ""), 2),
        )

        result = build_task_result(plan, outcomes)
        self.assertEqual(result.task_id, "kb-instruction-001")
        self.assertEqual(result.status, "ready")
        self.assertEqual(
            result.source, OutputRef("extract_instruction", "")
        )
        # Ревизия источника, а не последней операции check_structure.
        self.assertEqual(result.revision, 2)
        self.assertEqual(result.value, extraction_value)
        self.assertIsNot(result.value, True)
        self.assertIsNone(result.error)

        checker = ExternalCheckerStub()
        self.assertTrue(checker.check(result))
        self.assertIs(checker.received, result.value)
        self.assertIsInstance(checker.received, Mapping)
        self.assertEqual(
            checker.received["instruction"], extraction_value["instruction"]
        )
        self.assertEqual(
            checker.received["deadline"], extraction_value["deadline"]
        )
        self.assertIsNot(checker.received, True)

    def test_rejected_find_file_blocks_dependents_without_executor_calls(self):
        (
            plan,
            executors,
            verifiers,
            find_executor,
            extract_executor,
            check_executor,
            _,
        ) = build_flow(find_path="docs/z.md")
        outcomes, revision = test_driver(plan, executors, verifiers)
        self.assertEqual(revision, 0)
        self.assertEqual(len(find_executor.calls), 1)
        self.assertEqual(len(extract_executor.calls), 0)
        self.assertEqual(len(check_executor.calls), 0)
        self.assertEqual(outcomes["find_file"].status, "rejected")
        self.assertEqual(outcomes["extract_instruction"].status, "blocked")
        self.assertEqual(outcomes["check_structure"].status, "blocked")
        self.assertEqual(
            [entry.status for entry in outcomes.values()],
            ["rejected", "blocked", "blocked"],
        )
        result = build_task_result(plan, outcomes)
        self.assertEqual(result.status, "blocked")
        self.assertEqual(result.source, OutputRef("extract_instruction", ""))
        self.assertIsNone(result.revision)
        self.assertIsNone(result.value)
        self.assertEqual(result.error, "source_blocked")

    def test_rejected_extract_transfers_status_and_blocks_check(self):
        (
            plan,
            executors,
            verifiers,
            find_executor,
            extract_executor,
            check_executor,
            _,
        ) = build_flow(extraction_value={"instruction": 123, "deadline": None})
        outcomes, revision = test_driver(plan, executors, verifiers)
        self.assertEqual(revision, 1)
        self.assertEqual(len(find_executor.calls), 1)
        self.assertEqual(len(extract_executor.calls), 1)
        self.assertEqual(len(check_executor.calls), 0)
        self.assertEqual(outcomes["find_file"].status, "accepted")
        self.assertEqual(outcomes["extract_instruction"].status, "rejected")
        self.assertEqual(outcomes["check_structure"].status, "blocked")
        result = build_task_result(plan, outcomes)
        self.assertEqual(result.status, "rejected")
        self.assertEqual(result.error, "source_rejected")
        self.assertIsNone(result.revision)
        self.assertIsNone(result.value)


if __name__ == "__main__":
    unittest.main()
