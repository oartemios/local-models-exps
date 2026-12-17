import json
import sys
import unittest
from unittest import mock
from types import MappingProxyType
from typing import get_args, get_type_hints

from harness import (
    AcceptedOutput,
    ArtifactRef,
    ContractError,
    Effect,
    ExecutionEnv,
    ExecutionResult,
    ExecutionStatus,
    ExecutorKind,
    Limits,
    OpOutcome,
    OpStatus,
    Operation,
    Origin,
    OutputRef,
    PlanError,
    ResolvedInputs,
    RetryPolicy,
    RouteDecision,
    StateView,
    StaticPlanner,
    TaskResult,
    TaskSpec,
    TaskStatus,
    TypeName,
    Verdict,
    accept_output,
    canonical_json,
    freeze,
    task_from_json,
    to_json_value,
)
from harness.tests.helpers import make_operation, make_task, minimal_task_dict


class IntSubclass(int):
    pass


class FloatSubclass(float):
    pass


class StrSubclass(str):
    def __str__(self):
        return "changed-by-str"


def nested_containers(depth):
    value = 1
    for _ in range(depth):
        value = {"k": value}
    return value


def nested_ref(levels, target="a"):
    value = {"$ref": {"op_id": target, "pointer": ""}}
    for _ in range(levels):
        value = {"k": value}
    return value


class FreezeTests(unittest.TestCase):
    def test_operation_freezes_nested_containers_against_mutation(self):
        raw = {"nested": {"x": 1}, "arr": [1, [2]]}
        op = make_operation(
            inputs=raw, input_types={"nested": "object", "arr": "array"}
        )
        raw["nested"]["x"] = 99
        raw["arr"].append(3)
        raw["arr"][1].append(4)
        self.assertEqual(op.inputs["nested"]["x"], 1)
        self.assertEqual(op.inputs["arr"], (1, (2,)))
        with self.assertRaises(TypeError):
            op.inputs["nested"]["x"] = 5
        with self.assertRaises(TypeError):
            op.inputs["arr"][0] = 5

    def test_foreign_proxy_with_mutable_base_is_copied(self):
        base = {"inner": {"value": 1}}
        proxy = MappingProxyType(base)
        op = make_operation(inputs={"p": proxy}, input_types={"p": "object"})
        base["inner"]["value"] = 2
        self.assertEqual(op.inputs["p"]["inner"]["value"], 1)

    def test_freeze_rejects_cycles_and_unsupported_types(self):
        cyclic_list = []
        cyclic_list.append(cyclic_list)
        with self.assertRaises(ContractError) as ctx:
            make_operation(
                inputs={"x": cyclic_list}, input_types={"x": "array"}
            )
        self.assertEqual(ctx.exception.code, "invalid_shape")
        cyclic_dict = {}
        cyclic_dict["self"] = cyclic_dict
        with self.assertRaises(ContractError) as ctx:
            make_operation(inputs={"x": cyclic_dict}, input_types={"x": "object"})
        self.assertEqual(ctx.exception.code, "invalid_shape")
        for bad in ({1, 2}, b"bytes", OutputRef("a", ""), object()):
            with self.assertRaises(ContractError) as ctx:
                make_operation(inputs={"x": bad}, input_types={"x": "object"})
            self.assertEqual(ctx.exception.code, "invalid_shape")
        with self.assertRaises(ContractError) as ctx:
            make_operation(inputs={"x": {1: "a"}}, input_types={"x": "object"})
        self.assertEqual(ctx.exception.code, "invalid_shape")
        for bad_float in (float("inf"), float("-inf"), float("nan")):
            with self.assertRaises(ContractError) as ctx:
                make_operation(inputs={"x": bad_float}, input_types={"x": "number"})
            self.assertEqual(ctx.exception.code, "invalid_shape")

    def test_other_contracts_freeze_values_and_metadata(self):
        meta = {"nested": {"k": 1}}
        task = make_task([make_operation()], metadata=meta)
        meta["nested"]["k"] = 2
        self.assertEqual(task.metadata["nested"]["k"], 1)

        result_value = {"a": [1]}
        result = ExecutionResult(
            status="completed",
            value=result_value,
            executor_version="stub-1",
            usage={"calls": {"value": 0}},
        )
        result_value["a"].append(2)
        self.assertEqual(result.value["a"], (1,))
        self.assertEqual(result.usage["calls"]["value"], 0)

        accepted_raw = {"a": {"b": 1}}
        accepted = AcceptedOutput("task-1", "a", 1, accepted_raw)
        accepted_raw["a"]["b"] = 2
        self.assertEqual(accepted.value["a"]["b"], 1)

        task_value_raw = {"x": [1]}
        task_result = TaskResult(
            task_id="task-1",
            status="ready",
            source=OutputRef("a", ""),
            revision=1,
            value=task_value_raw,
        )
        task_value_raw["x"].append(2)
        self.assertEqual(task_result.value["x"], (1,))

    def test_scalar_subclasses_and_foreign_keys_rejected(self):
        bad_int = IntSubclass(1)
        bad_int.note = "mutable"
        with self.assertRaises(ContractError) as ctx:
            make_operation(inputs={"x": bad_int}, input_types={"x": "integer"})
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "scalar_subclass")
        with self.assertRaises(ContractError) as ctx:
            ExecutionResult(
                status="completed", value=bad_int, executor_version="stub-1"
            )
        self.assertEqual(ctx.exception.code, "invalid_shape")
        bad_int.note = "mutated-after-rejection"
        self.assertEqual(bad_int.note, "mutated-after-rejection")

        bad_float = FloatSubclass(1.5)
        with self.assertRaises(ContractError) as ctx:
            freeze({"x": bad_float})
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "scalar_subclass")

        bad_str = StrSubclass("value")
        with self.assertRaises(ContractError) as ctx:
            make_operation(inputs={"x": bad_str}, input_types={"x": "string"})
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "scalar_subclass")
        with self.assertRaises(ContractError) as ctx:
            to_json_value({"x": bad_str})
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "scalar_subclass")

        key_subclass = {StrSubclass("key"): 1}
        with self.assertRaises(ContractError) as ctx:
            make_operation(inputs=key_subclass, input_types={"key": "integer"})
        self.assertEqual(ctx.exception.code, "invalid_shape")
        with self.assertRaises(ContractError) as ctx:
            to_json_value(key_subclass)
        self.assertEqual(ctx.exception.code, "invalid_shape")

        # Обычные точные скаляры и ключи проходят без приведения.
        frozen = freeze({"a": [True, 1, 1.5, "текст"], "b": None})
        self.assertIsInstance(frozen["a"][0], bool)
        self.assertIs(type(frozen["a"][1]), int)
        self.assertIs(type(frozen["a"][2]), float)
        self.assertIs(type(frozen["a"][3]), str)
        self.assertIsNone(frozen["b"])
        self.assertEqual(to_json_value(frozen), {
            "a": [True, 1, 1.5, "текст"], "b": None
        })

    def test_surrogate_strings_rejected_by_freeze_and_projection(self):
        bad = "prefix\ud800suffix"
        with self.assertRaises(ContractError) as ctx:
            make_operation(inputs={"x": bad}, input_types={"x": "string"})
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "surrogate")
        with self.assertRaises(ContractError) as ctx:
            make_task([make_operation()], metadata={"note": bad})
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "surrogate")
        with self.assertRaises(ContractError) as ctx:
            TaskSpec(
                schema_version=1,
                task_id="t",
                goal="g",
                operations=(make_operation(),),
                workspace_ref="w",
                limits=Limits(10, 1),
                result_ref=OutputRef("a", ""),
                metadata={"note": bad},
            )
        self.assertEqual(ctx.exception.code, "invalid_shape")
        with self.assertRaises(ContractError) as ctx:
            to_json_value({"x": bad})
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "surrogate")
        with self.assertRaises(ContractError) as ctx:
            freeze({bad: 1})
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "surrogate")
        with self.assertRaises(ContractError) as ctx:
            canonical_json({"x": bad})
        self.assertEqual(ctx.exception.code, "invalid_shape")

    def test_depth_limit_for_python_values(self):
        with self.assertRaises(ContractError) as ctx:
            make_operation(
                inputs={"x": nested_containers(150)},
                input_types={"x": "object"},
            )
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "depth_limit")
        with self.assertRaises(ContractError) as ctx:
            ExecutionResult(
                status="completed",
                value=nested_containers(150),
                executor_version="stub-1",
            )
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "depth_limit")
        with self.assertRaises(ContractError) as ctx:
            to_json_value(nested_containers(150))
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "depth_limit")
        shallow = nested_containers(5)
        op = make_operation(
            inputs={"x": shallow}, input_types={"x": "object"}
        )
        self.assertEqual(op.inputs["x"], shallow)

    def test_closed_literal_annotations(self):
        self.assertEqual(
            get_args(ExecutorKind), ("code", "tool", "llm")
        )
        self.assertEqual(
            set(get_args(ExecutionStatus)),
            {"completed", "error", "timeout", "unavailable", "cancelled"},
        )
        self.assertEqual(
            set(get_args(OpStatus)),
            {"pending", "accepted", "rejected", "failed", "blocked", "skipped"},
        )
        self.assertEqual(
            set(get_args(TaskStatus)),
            {"ready", "rejected", "blocked", "failed", "skipped"},
        )
        self.assertEqual(
            set(get_args(Effect)),
            {"pure", "read", "write", "external"},
        )
        self.assertEqual(
            set(get_args(TypeName)),
            {"null", "boolean", "object", "array", "string", "integer", "number"},
        )
        op_hints = get_type_hints(Operation)
        self.assertEqual(set(get_args(op_hints["execution"])), {"code", "tool", "llm"})
        self.assertEqual(
            set(get_args(op_hints["effect"])),
            {"pure", "read", "write", "external"},
        )
        self.assertIs(op_hints["kind"], str)
        self.assertEqual(
            set(get_args(get_type_hints(ExecutionResult)["status"])),
            {"completed", "error", "timeout", "unavailable", "cancelled"},
        )
        self.assertEqual(
            set(get_args(get_type_hints(OpOutcome)["status"])),
            {"pending", "accepted", "rejected", "failed", "blocked", "skipped"},
        )
        self.assertEqual(
            set(get_args(get_type_hints(TaskResult)["status"])),
            {"ready", "rejected", "blocked", "failed", "skipped"},
        )
        self.assertEqual(
            set(get_args(get_type_hints(RouteDecision)["executor_kind"])),
            {"code", "tool", "llm"},
        )

    def test_to_json_value_returns_fresh_containers(self):
        op = make_operation(
            inputs={"nested": {"x": [1, 2]}},
            input_types={"nested": "object"},
        )
        projected = to_json_value(op.inputs)
        self.assertIsInstance(projected, dict)
        self.assertIsInstance(projected["nested"], dict)
        self.assertIsInstance(projected["nested"]["x"], list)
        projected["nested"]["x"].append(3)
        self.assertEqual(op.inputs["nested"]["x"], (1, 2))

    def test_canonical_json_sorts_compacts_and_rejects_nan(self):
        self.assertEqual(
            canonical_json({"b": 1, "a": [2, {"c": 3}]}),
            '{"a":[2,{"c":3}],"b":1}',
        )
        self.assertEqual(canonical_json({"к": "я"}), '{"к":"я"}')
        self.assertEqual(
            canonical_json(Operation(
                op_id="a",
                kind="k",
                execution="code",
                inputs={"x": {"b": 1, "a": [1]}},
                input_types={"x": "object"},
                verifier_id="v",
                limits=Limits(1, 1),
                effect="pure",
            ).inputs),
            '{"x":{"a":[1],"b":1}}',
        )
        for bad in (float("nan"), float("inf")):
            with self.assertRaises(ContractError) as ctx:
                canonical_json({"x": bad})
            self.assertEqual(ctx.exception.code, "invalid_shape")


class TextFieldPolicyTests(unittest.TestCase):
    def test_str_subclasses_rejected_in_identity_and_text_fields(self):
        bad = StrSubclass("value")
        with self.assertRaises(ContractError) as ctx:
            make_operation(bad)
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "scalar_subclass")
        for kwargs in (
            dict(kind=bad),
            dict(execution=bad),
            dict(verifier_id=bad),
            dict(effect=bad),
        ):
            base = dict(
                op_id="a",
                kind="extract",
                execution="llm",
                inputs={},
                input_types={},
                verifier_id="v",
                limits=Limits(10, 1),
                effect="pure",
            )
            base.update(kwargs)
            with self.assertRaises(ContractError) as ctx:
                Operation(**base)
            self.assertEqual(ctx.exception.code, "invalid_shape")
            self.assertEqual(ctx.exception.detail, "scalar_subclass")
        with self.assertRaises(ContractError) as ctx:
            OutputRef(bad, "")
        self.assertEqual(ctx.exception.code, "invalid_shape")
        with self.assertRaises(ContractError) as ctx:
            OutputRef("a", bad)
        self.assertEqual(ctx.exception.code, "invalid_shape")
        with self.assertRaises(ContractError) as ctx:
            ArtifactRef(bad)
        self.assertEqual(ctx.exception.code, "invalid_shape")
        with self.assertRaises(ContractError) as ctx:
            make_task([make_operation()], task_id=bad)
        self.assertEqual(ctx.exception.code, "invalid_shape")
        with self.assertRaises(ContractError) as ctx:
            ExecutionResult(
                status="completed",
                value=None,
                executor_version=bad,
            )
        self.assertEqual(ctx.exception.code, "invalid_shape")
        with self.assertRaises(ContractError) as ctx:
            ExecutionResult(
                status="completed",
                value=None,
                executor_version="v1",
                raw_text=bad,
            )
        self.assertEqual(ctx.exception.code, "invalid_shape")
        with self.assertRaises(ContractError) as ctx:
            AcceptedOutput(bad, "a", 1, None)
        self.assertEqual(ctx.exception.code, "invalid_shape")
        with self.assertRaises(ContractError) as ctx:
            TaskResult(
                task_id=bad,
                status="ready",
                source=OutputRef("a", ""),
                revision=1,
                value=None,
            )
        self.assertEqual(ctx.exception.code, "invalid_shape")
        with self.assertRaises(ContractError) as ctx:
            RouteDecision(
                executor_kind="llm",
                executor_ref=bad,
                policy_id="p",
                policy_version="1",
                reason="r",
                backend_ref="role",
            )
        self.assertEqual(ctx.exception.code, "invalid_shape")
        with self.assertRaises(ContractError) as ctx:
            RouteDecision(
                executor_kind="llm",
                executor_ref="e",
                policy_id="p",
                policy_version="1",
                reason="r",
                backend_ref=bad,
            )
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "scalar_subclass")
        with self.assertRaises(ContractError) as ctx:
            Verdict(
                accepted=True,
                status="accepted",
                verifier_version="v1",
                diagnostics=(bad,),
            )
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "scalar_subclass")
        with self.assertRaises(ContractError) as ctx:
            Verdict(
                accepted=False,
                status="rejected",
                verifier_version="v1",
                bad_fields=(bad,),
            )
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "scalar_subclass")
        with self.assertRaises(ContractError) as ctx:
            ResolvedInputs(
                values={},
                provenance={
                    bad: Origin(OutputRef("a", ""), 1),
                },
            )
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "scalar_subclass")

    def test_surrogates_rejected_in_text_fields_and_error_messages_stable(self):
        bad = "bad\ud800text"
        cases = [
            lambda: make_operation(bad),
            lambda: OutputRef(bad, ""),
            lambda: ArtifactRef(bad),
            lambda: make_task([make_operation()], goal=bad),
            lambda: ExecutionResult(
                status="completed",
                value=None,
                executor_version="v1",
                raw_text=bad,
            ),
            lambda: TaskResult(
                task_id="t",
                status="failed",
                source=OutputRef("a", ""),
                revision=None,
                value=None,
                error=bad,
            ),
            lambda: RouteDecision(
                executor_kind="code",
                executor_ref="e",
                policy_id="p",
                policy_version="1",
                reason=bad,
            ),
            lambda: Verdict(
                accepted=True,
                status="accepted",
                verifier_version="v1",
                diagnostics=(bad,),
            ),
            lambda: Verdict(
                accepted=False,
                status="rejected",
                verifier_version="v1",
                bad_fields=(bad,),
            ),
            lambda: ExecutionEnv(workspace_ref=bad, deadline_ns=1),
            lambda: StateView(task_id=bad, revision=0),
            lambda: ResolvedInputs(
                values={},
                provenance={bad: Origin(OutputRef("a", ""), 1)},
            ),
        ]
        for factory in cases:
            with self.assertRaises(ContractError) as ctx:
                factory()
            self.assertEqual(ctx.exception.code, "invalid_shape")
            self.assertEqual(ctx.exception.detail, "surrogate")
        accepted_verdict = Verdict(
            accepted=True, status="accepted", verifier_version="v1"
        )
        completed = ExecutionResult(
            status="completed", value=None, executor_version="v1"
        )
        with self.assertRaises(ContractError) as ctx:
            accept_output(bad, "a", 1, completed, accepted_verdict)
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "surrogate")
        with self.assertRaises(ContractError) as ctx:
            accept_output("t", bad, 1, completed, accepted_verdict)
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "surrogate")
        messages = []
        for _ in range(2):
            with self.assertRaises(ContractError) as ctx:
                make_operation(bad)
            messages.append(str(ctx.exception))
        self.assertEqual(messages[0], messages[1])

    def test_normal_text_and_cyrillic_are_accepted(self):
        op = make_operation(
            "операция-1",
            kind="проверка",
            verifier_id="проверка.v1",
        )
        task = make_task([op], goal="цель", workspace_ref="рабочая область")
        self.assertEqual(task.goal, "цель")
        result = ExecutionResult(
            status="completed",
            value="текст",
            executor_version="v1",
            raw_text="ответ",
            finish_reason="stop",
        )
        self.assertEqual(result.raw_text, "ответ")
        verdict = Verdict(
            accepted=True,
            status="accepted",
            verifier_version="v1",
            diagnostics=("ошибка",),
            bad_fields=("поле",),
        )
        self.assertEqual(verdict.diagnostics, ("ошибка",))
        decision = RouteDecision(
            executor_kind="llm",
            executor_ref="исполнитель",
            policy_id="политика",
            policy_version="1",
            reason="причина",
            backend_ref="роль",
        )
        self.assertEqual(decision.reason, "причина")
        output = accept_output(
            "задача-1", "операция-1", 1, result, verdict
        )
        self.assertEqual(output.task_id, "задача-1")
        self.assertEqual(OutputRef("a", "/ключ").pointer, "/ключ")
        self.assertEqual(ArtifactRef("артефакт").ref, "артефакт")


class RouteDecisionTests(unittest.TestCase):
    def test_valid_decisions(self):
        llm = RouteDecision(
            executor_kind="llm",
            executor_ref="executor.local",
            policy_id="policy-w",
            policy_version="1",
            reason="primary_for_kind",
            backend_ref="primary",
        )
        self.assertEqual(llm.backend_ref, "primary")
        for kind in ("code", "tool"):
            decision = RouteDecision(
                executor_kind=kind,
                executor_ref="executor.local",
                policy_id="policy-w",
                policy_version="1",
                reason="explicit_execution",
            )
            self.assertIsNone(decision.backend_ref)

    def test_invalid_backend_ref_and_fallback(self):
        base = dict(
            executor_ref="executor.local",
            policy_id="policy-w",
            policy_version="1",
            reason="explicit_execution",
        )
        for value in (None, "", "   "):
            with self.assertRaises(ContractError) as ctx:
                RouteDecision(executor_kind="llm", backend_ref=value, **base)
            self.assertEqual(ctx.exception.code, "invalid_backend_ref")
        for kind in ("code", "tool"):
            for value in ("primary", 5):
                with self.assertRaises(ContractError) as ctx:
                    RouteDecision(executor_kind=kind, backend_ref=value, **base)
                self.assertEqual(ctx.exception.code, "invalid_backend_ref")
        with self.assertRaises(ContractError) as ctx:
            RouteDecision(
                executor_kind="code", fallback_ref="backup", **base
            )
        self.assertEqual(ctx.exception.code, "fallback_forbidden")
        with self.assertRaises(ContractError) as ctx:
            RouteDecision(
                executor_kind="llm", backend_ref="primary",
                fallback_ref="backup", **base
            )
        self.assertEqual(ctx.exception.code, "fallback_forbidden")
        with self.assertRaises(ContractError) as ctx:
            RouteDecision(executor_kind="other", **base)
        self.assertEqual(ctx.exception.code, "invalid_shape")


class OutcomeAndVerdictTests(unittest.TestCase):
    def test_op_outcome_invariants(self):
        output = AcceptedOutput("task-1", "a", 1, None)
        accepted = OpOutcome("accepted", output)
        self.assertIs(accepted.output, output)
        self.assertIsNone(OpOutcome("rejected").output)
        for status in ("pending", "rejected", "failed", "blocked", "skipped"):
            self.assertEqual(OpOutcome(status).status, status)
        with self.assertRaises(ContractError) as ctx:
            OpOutcome("accepted")
        self.assertEqual(ctx.exception.code, "invalid_outcome")
        with self.assertRaises(ContractError) as ctx:
            OpOutcome("rejected", output)
        self.assertEqual(ctx.exception.code, "invalid_outcome")
        with self.assertRaises(ContractError) as ctx:
            OpOutcome("unknown")
        self.assertEqual(ctx.exception.code, "invalid_outcome")

    def test_verdict_invariants(self):
        accepted = Verdict(
            accepted=True,
            status="accepted",
            verifier_version="v1",
            bad_fields=(),
            diagnostics=("ok",),
            evidence_refs=(ArtifactRef("artifact-1"),),
        )
        self.assertTrue(accepted.accepted)
        rejected = Verdict(
            accepted=False, status="rejected", verifier_version="v1"
        )
        self.assertFalse(rejected.accepted)
        for kwargs in (
            dict(accepted=True, status="rejected"),
            dict(accepted=False, status="accepted"),
            dict(accepted=True, status="other"),
        ):
            with self.assertRaises(ContractError) as ctx:
                Verdict(verifier_version="v1", **kwargs)
            self.assertEqual(ctx.exception.code, "invalid_verdict")

    def test_execution_result_failure_value_must_be_none(self):
        with self.assertRaises(ContractError) as ctx:
            ExecutionResult(status="error", value={"x": 1}, executor_version="v1")
        self.assertEqual(ctx.exception.code, "invalid_shape")
        ExecutionResult(status="error", value=None, executor_version="v1")


class JsonBoundaryTests(unittest.TestCase):
    def test_valid_minimal_task(self):
        task = task_from_json(json.dumps(minimal_task_dict()))
        self.assertEqual(task.schema_version, 1)
        self.assertEqual(task.task_id, "task-1")
        self.assertEqual(len(task.operations), 1)
        self.assertEqual(task.result_ref, OutputRef("a", ""))
        self.assertEqual(dict(task.metadata), {})

    def test_duplicate_keys_at_any_depth(self):
        text = json.dumps(minimal_task_dict())
        duplicate_nested = text.replace(
            '"operations": [', '"operations": [', 1
        ).replace(
            '"inputs": {}', '"inputs": {"x": 1, "x": 2}', 1
        )
        with self.assertRaises(PlanError) as ctx:
            task_from_json(duplicate_nested)
        self.assertEqual(ctx.exception.code, "duplicate_key")
        data = minimal_task_dict()
        data["metadata"] = {"a": 1, "a": 2}
        # json.dumps with dict cannot keep duplicates, inject text directly.
        raw = json.dumps(minimal_task_dict())[:-1] + ',"metadata":{"a":1,"a":2}}'
        with self.assertRaises(PlanError) as ctx:
            task_from_json(raw)
        self.assertEqual(ctx.exception.code, "duplicate_key")

    def test_invalid_json_variants(self):
        for text in ("{", "[]", "1", '"a"', "null"):
            with self.assertRaises(PlanError) as ctx:
                task_from_json(text)
            self.assertEqual(ctx.exception.code, "invalid_json")
        data = minimal_task_dict()
        data["metadata"] = {"x": 1}
        raw = json.dumps(data).replace('"x": 1', '"x": NaN')
        with self.assertRaises(PlanError) as ctx:
            task_from_json(raw)
        self.assertEqual(ctx.exception.code, "invalid_json")
        raw = json.dumps(data).replace('"x": 1', '"x": 1e999')
        with self.assertRaises(PlanError) as ctx:
            task_from_json(raw)
        self.assertEqual(ctx.exception.code, "invalid_json")

    def test_schema_version_checks(self):
        data = minimal_task_dict()
        del data["schema_version"]
        with self.assertRaises(PlanError) as ctx:
            task_from_json(json.dumps(data))
        self.assertEqual(ctx.exception.code, "invalid_shape")
        for version in (True, 2, "1"):
            data = minimal_task_dict()
            data["schema_version"] = version
            with self.assertRaises(PlanError) as ctx:
                task_from_json(json.dumps(data))
            self.assertEqual(ctx.exception.code, "unsupported_version")
        data = minimal_task_dict()
        data["schema_version"] = []
        with self.assertRaises(PlanError) as ctx:
            task_from_json(json.dumps(data))
        self.assertEqual(ctx.exception.code, "invalid_shape")

    def test_missing_extra_and_wrong_containers(self):
        for field in ("task_id", "goal", "operations", "workspace_ref",
                      "limits", "result_ref"):
            data = minimal_task_dict()
            del data[field]
            with self.assertRaises(PlanError) as ctx:
                task_from_json(json.dumps(data))
            self.assertEqual(ctx.exception.code, "invalid_shape")
        data = minimal_task_dict()
        data["extra"] = 1
        with self.assertRaises(PlanError) as ctx:
            task_from_json(json.dumps(data))
        self.assertEqual(ctx.exception.code, "invalid_shape")
        data = minimal_task_dict()
        data["operations"] = {}
        with self.assertRaises(PlanError) as ctx:
            task_from_json(json.dumps(data))
        self.assertEqual(ctx.exception.code, "invalid_shape")
        data = minimal_task_dict()
        op = data["operations"][0]
        op["limits"]["deadline_ns"] = True
        with self.assertRaises(PlanError) as ctx:
            task_from_json(json.dumps(data))
        self.assertEqual(ctx.exception.code, "invalid_shape")
        data = minimal_task_dict()
        data["operations"][0]["cacheable"] = 1
        with self.assertRaises(PlanError) as ctx:
            task_from_json(json.dumps(data))
        self.assertEqual(ctx.exception.code, "invalid_shape")
        data = minimal_task_dict()
        data["operations"][0]["retry_policy"] = {"max_attempts": 1, "extra": 0}
        with self.assertRaises(PlanError) as ctx:
            task_from_json(json.dumps(data))
        self.assertEqual(ctx.exception.code, "invalid_shape")

    def test_invalid_ref_forms(self):
        cases = [
            {"file": {"$ref": {"op_id": "a"}}},
            {"file": {"$ref": {"op_id": "a", "pointer": "", "extra": "x"}}},
            {"file": {"$ref": {"op_id": "a", "pointer": ""}, "other": 1}},
            {"file": {"$ref": {"op_id": 1, "pointer": ""}}},
            {"file": {"$ref": "a"}},
            {"file": {"nested": [{"$ref": {"op_id": "a"}}]}},
        ]
        for inputs in cases:
            data = minimal_task_dict()
            op = data["operations"][0]
            op["inputs"] = inputs
            op["input_types"] = {key: "string" for key in inputs}
            with self.assertRaises(PlanError) as ctx:
                task_from_json(json.dumps(data))
            self.assertEqual(ctx.exception.code, "invalid_ref")
        for result_ref in (
            {"$ref": {"op_id": "a"}},
            {"$ref": {"op_id": "a", "pointer": "", "extra": 1}},
            {"$ref": {"op_id": "a", "pointer": ""}, "x": 1},
            "a",
            None,
        ):
            data = minimal_task_dict()
            data["result_ref"] = result_ref
            with self.assertRaises(PlanError) as ctx:
                task_from_json(json.dumps(data))
            self.assertEqual(ctx.exception.code, "invalid_ref")

    def test_root_inputs_ref_rejected_and_nested_ref_allowed(self):
        data = minimal_task_dict()
        op = data["operations"][0]
        op["inputs"] = {"$ref": {"op_id": "a", "pointer": "/x"}}
        op["input_types"] = {"$ref": "object"}
        with self.assertRaises(PlanError) as ctx:
            task_from_json(json.dumps(data))
        self.assertEqual(ctx.exception.code, "invalid_ref")
        self.assertEqual(ctx.exception.op_id, "a")
        # Вложенная ссылка в значении верхнего поля допустима.
        data = minimal_task_dict()
        op = data["operations"][0]
        op["inputs"] = {
            "wrapper": {"inner": [{"$ref": {"op_id": "a", "pointer": ""}}]}
        }
        op["input_types"] = {"wrapper": "object"}
        task = task_from_json(json.dumps(data))
        self.assertEqual(len(task.operations), 1)

    def test_utf8_surrogates_and_paired_escapes_on_boundary(self):
        base = json.dumps(minimal_task_dict())[:-1]
        escaped = base + ',"metadata":{"note":"\\ud800"}}'
        with self.assertRaises(PlanError) as ctx:
            task_from_json(escaped)
        self.assertEqual(ctx.exception.code, "invalid_json")
        data = minimal_task_dict()
        data["metadata"] = {"note": "\ud800"}
        literal = json.dumps(data, ensure_ascii=False)
        with self.assertRaises(PlanError) as ctx:
            task_from_json(literal)
        self.assertEqual(ctx.exception.code, "invalid_json")
        escaped_key = base + ',"metadata":{"\\ud800":1}}'
        with self.assertRaises(PlanError) as ctx:
            task_from_json(escaped_key)
        self.assertEqual(ctx.exception.code, "invalid_json")
        paired = base + ',"metadata":{"note":"\\ud83d\\ude00"}}'
        task = task_from_json(paired)
        self.assertEqual(task.metadata["note"], "\U0001F600")
        cyrillic = base + ',"metadata":{"note":"Привет, мир"}}'
        task = task_from_json(cyrillic)
        self.assertEqual(task.metadata["note"], "Привет, мир")
        self.assertEqual(
            canonical_json({"к": "я", "emoji": "\U0001F600"}),
            '{"emoji":"\U0001F600","к":"я"}',
        )

    def test_deep_json_rejected_with_typed_errors(self):
        data = minimal_task_dict()
        data["metadata"] = {"deep": nested_containers(150)}
        with self.assertRaises(PlanError) as ctx:
            task_from_json(json.dumps(data))
        self.assertEqual(ctx.exception.code, "invalid_shape")
        data = minimal_task_dict()
        op = data["operations"][0]
        op["inputs"] = {"x": nested_containers(150)}
        op["input_types"] = {"x": "object"}
        with self.assertRaises(PlanError) as ctx:
            task_from_json(json.dumps(data))
        self.assertEqual(ctx.exception.code, "invalid_shape")
        deep_raw = (
            json.dumps(minimal_task_dict())[:-1]
            + ',"metadata":'
            + '{"a":' * 2000
            + "1"
            + "}" * 2000
            + "}"
        )
        with self.assertRaises(PlanError) as ctx:
            task_from_json(deep_raw)
        self.assertEqual(ctx.exception.code, "invalid_shape")
        data = minimal_task_dict()
        data["metadata"] = {"deep": nested_containers(5)}
        task = task_from_json(json.dumps(data))
        self.assertEqual(task.metadata["deep"]["k"]["k"]["k"]["k"]["k"], 1)

    def test_deep_ref_node_reports_exact_path(self):
        # inputs: корень + 98 обёрток + узел $ref + внутренний dict = 101 > 100.
        data = minimal_task_dict()
        op = data["operations"][0]
        op["inputs"] = {"x": nested_ref(98)}
        op["input_types"] = {"x": "object"}
        with self.assertRaises(PlanError) as ctx:
            task_from_json(json.dumps(data))
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.op_id, "a")
        self.assertNotEqual(ctx.exception.path, "/operations/0")
        expected = "/operations/0/inputs/x" + "/k" * 98 + "/$ref"
        self.assertEqual(ctx.exception.path, expected)
        # На границе 100 (корень + 97 обёрток + узел + inner) проходит.
        data = minimal_task_dict()
        op = data["operations"][0]
        op["inputs"] = {"x": nested_ref(97)}
        op["input_types"] = {"x": "object"}
        task = task_from_json(json.dumps(data))
        self.assertEqual(len(task.operations), 1)

    def test_typespec_shape_code_differs_for_json_and_python(self):
        data = minimal_task_dict()
        op = data["operations"][0]
        op["inputs"] = {"x": "s"}
        op["input_types"] = {"x": 5}
        with self.assertRaises(PlanError) as ctx:
            task_from_json(json.dumps(data))
        self.assertEqual(ctx.exception.code, "invalid_shape")
        python_op = make_operation(
            "a", inputs={"x": "s"}, input_types={"x": 5}
        )
        with self.assertRaises(PlanError) as ctx:
            StaticPlanner().plan(make_task([python_op]))
        self.assertEqual(ctx.exception.code, "invalid_type_spec")

    def test_schema_is_not_scanned_for_refs(self):
        data = minimal_task_dict()
        data["operations"][0]["output_schema"] = {"$ref": "not-a-ref"}
        data["metadata"] = {"$ref": {"any": "data"}}
        task = task_from_json(json.dumps(data))
        self.assertEqual(
            task.operations[0].output_schema["$ref"], "not-a-ref"
        )
        self.assertEqual(task.metadata["$ref"]["any"], "data")


class SerializationErrorTests(unittest.TestCase):
    def test_canonical_json_wraps_dumps_failure(self):
        # Детерминированная проверка обёртки независимо от лимита int->str.
        with mock.patch(
            "harness.contracts.json.dumps", side_effect=ValueError
        ):
            with self.assertRaises(ContractError) as ctx:
                canonical_json({"x": 1})
        self.assertEqual(ctx.exception.code, "serialization_failed")

    @unittest.skipUnless(
        hasattr(sys, "get_int_max_str_digits")
        and 0 < sys.get_int_max_str_digits() < 4501,
        "глобальный лимит Python на длину int-строки недоступен или отключён",
    )
    def test_large_int_serialization_fails_with_typed_error(self):
        limit_before = sys.get_int_max_str_digits()
        with self.assertRaises(ContractError) as ctx:
            canonical_json(freeze(10**4500))
        self.assertEqual(ctx.exception.code, "serialization_failed")
        with self.assertRaises(ContractError) as ctx:
            canonical_json({"x": [10**4500]})
        self.assertEqual(ctx.exception.code, "serialization_failed")
        self.assertEqual(sys.get_int_max_str_digits(), limit_before)

    def test_regular_values_still_serialize(self):
        self.assertEqual(
            canonical_json(
                {
                    "z": None,
                    "a": [1, 2.5, "строка", None, True],
                    "nested": {"b": {"c": [0]}},
                }
            ),
            '{"a":[1,2.5,"строка",null,true],"nested":{"b":{"c":[0]}},"z":null}',
        )


if __name__ == "__main__":
    unittest.main()
