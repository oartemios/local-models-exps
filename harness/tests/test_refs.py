import json
import unittest

from harness import (
    AcceptedOutput,
    ContractError,
    ExecutionEnv,
    ExecutionResult,
    InputError,
    Limits,
    MAX_DEPTH,
    OpOutcome,
    Origin,
    OutputRef,
    PreparedInput,
    ResolvedInputs,
    StaticPlanner,
    StateView,
    Verdict,
    accept_output,
    build_task_result,
    canonical_json,
    read_pointer,
    resolve_inputs,
    to_json_value,
    validate_pointer,
)
from harness.tests.helpers import make_operation, make_task


def accepted(task_id, op_id, revision, value):
    return AcceptedOutput(task_id=task_id, op_id=op_id, revision=revision, value=value)


def accepted_outcome(task_id, op_id, revision, value):
    return OpOutcome("accepted", accepted(task_id, op_id, revision, value))


class PointerSyntaxTests(unittest.TestCase):
    def test_valid_pointer_forms(self):
        for pointer in (
            "",
            "/a",
            "/a/b",
            "/",
            "//",
            "/0",
            "/-",
            "/~0",
            "/~1",
            "/~0/~1",
            "/a~01b",
            "/%20",
        ):
            validate_pointer(pointer)

    def test_invalid_pointer_forms(self):
        for pointer in ("a", "#", "#/a", "~0", "/~", "/~2", "/a~x", "/a/~"):
            with self.assertRaises(InputError) as ctx:
                validate_pointer(pointer)
            self.assertEqual(ctx.exception.code, "invalid_pointer")
            self.assertEqual(ctx.exception.path, pointer)

    def test_read_pointer_objects_arrays_and_escapes(self):
        doc = {
            "a": {"b": [10, {"c": 20}]},
            "": "empty",
            "a/b": "slash",
            "a~b": "tilde",
            "a~1b": "literal",
            "0": "obj0",
            "-": "dash",
            "01": "zeroone",
            "%20": "pct",
            "n": None,
            "nested": {"": 5},
        }
        self.assertIs(read_pointer(doc, ""), doc)
        self.assertEqual(read_pointer(doc, "/a/b/0"), 10)
        self.assertEqual(read_pointer(doc, "/a/b/1/c"), 20)
        self.assertEqual(read_pointer(doc, "/"), "empty")
        self.assertEqual(read_pointer(doc, "/a~1b"), "slash")
        self.assertEqual(read_pointer(doc, "/a~0b"), "tilde")
        self.assertEqual(read_pointer(doc, "/a~01b"), "literal")
        self.assertEqual(read_pointer(doc, "/0"), "obj0")
        self.assertEqual(read_pointer(doc, "/-"), "dash")
        self.assertEqual(read_pointer(doc, "/01"), "zeroone")
        self.assertEqual(read_pointer(doc, "/%20"), "pct")
        self.assertIsNone(read_pointer(doc, "/n"))
        self.assertEqual(read_pointer(doc, "/nested/"), 5)
        # Отсутствие пустого ключа — missing.
        with self.assertRaises(InputError) as ctx:
            read_pointer({"a": 1}, "/")
        self.assertEqual(ctx.exception.code, "missing_path")

    def test_read_pointer_array_index_rules(self):
        doc = {"arr": ["zero", "one", "two"]}
        self.assertEqual(read_pointer(doc, "/arr/0"), "zero")
        self.assertEqual(read_pointer(doc, "/arr/2"), "two")
        for pointer in (
            "/arr/-",
            "/arr/01",
            "/arr/+1",
            "/arr/ 1",
            "/arr/1 ",
            "/arr/1.0",
            "/arr/\u0660",
        ):
            with self.assertRaises(InputError) as ctx:
                read_pointer(doc, pointer)
            self.assertEqual(ctx.exception.code, "invalid_index")
            self.assertEqual(ctx.exception.path, pointer)
        for pointer in (
            "/arr/3",
            "/arr/99999999999999999999999999999999999999999999999999",
            "/arr/" + "9" * 5000,
        ):
            with self.assertRaises(InputError) as ctx:
                read_pointer(doc, pointer)
            self.assertEqual(ctx.exception.code, "missing_path")
            self.assertEqual(ctx.exception.path, pointer)

    def test_read_pointer_missing_and_scalar_descent(self):
        doc = {"a": {"b": 1}, "n": None, "s": "text"}
        for pointer in ("/missing", "/a/missing", "/a/b/c", "/n/x", "/s/x"):
            with self.assertRaises(InputError) as ctx:
                read_pointer(doc, pointer)
            self.assertEqual(ctx.exception.code, "missing_path")
            self.assertEqual(ctx.exception.path, pointer)
        with self.assertRaises(InputError) as ctx:
            read_pointer(doc, "/~2")
        self.assertEqual(ctx.exception.code, "invalid_pointer")


class ResolveInputsTests(unittest.TestCase):
    def setUp(self):
        self.planner = StaticPlanner()

    def plan_with_literal(self, inputs, input_types=None):
        if input_types is None:
            input_types = {key: "object" for key in inputs}
        op = make_operation("a", inputs=inputs, input_types=input_types)
        return self.planner.plan(make_task([op]))

    def test_type_table_without_conversion(self):
        cases = [
            ("null", {"x": None}, True),
            ("null", {"x": 0}, False),
            ("boolean", {"x": True}, True),
            ("boolean", {"x": False}, True),
            ("boolean", {"x": 1}, False),
            ("boolean", {"x": "true"}, False),
            ("integer", {"x": 1}, True),
            ("integer", {"x": 0}, True),
            ("integer", {"x": True}, False),
            ("integer", {"x": False}, False),
            ("integer", {"x": 1.0}, False),
            ("integer", {"x": "1"}, False),
            ("integer", {"x": None}, False),
            ("number", {"x": 1}, True),
            ("number", {"x": 1.5}, True),
            ("number", {"x": True}, False),
            ("number", {"x": False}, False),
            ("number", {"x": "1"}, False),
            ("number", {"x": None}, False),
            ("string", {"x": "1"}, True),
            ("string", {"x": 1}, False),
            ("string", {"x": None}, False),
            ("object", {"x": {"a": 1}}, True),
            ("object", {"x": [1]}, False),
            ("object", {"x": None}, False),
            ("array", {"x": [1, 2]}, True),
            ("array", {"x": {"0": 1}}, False),
            ("array", {"x": "ab"}, False),
            ("array", {"x": None}, False),
            (("string", "null"), {"x": None}, True),
            (("string", "null"), {"x": "s"}, True),
            (("string", "null"), {"x": 1}, False),
            (("integer", "null"), {"x": 1}, True),
            (("integer", "null"), {"x": "1"}, False),
        ]
        for spec, inputs, ok in cases:
            plan = self.plan_with_literal(inputs, {"x": spec})
            if ok:
                resolved = resolve_inputs(plan, "a", {})
                if spec == "object":
                    self.assertEqual(resolved.values["x"], {"a": 1})
                elif spec == "array":
                    self.assertEqual(resolved.values["x"], (1, 2))
                else:
                    self.assertEqual(resolved.values["x"], inputs["x"])
            else:
                with self.assertRaises(InputError) as ctx:
                    resolve_inputs(plan, "a", {})
                self.assertEqual(ctx.exception.code, "type_mismatch")
                self.assertEqual(ctx.exception.path, "/x")

    def test_missing_vs_null(self):
        a = make_operation("a")
        b = make_operation(
            "b",
            depends_on=("a",),
            inputs={"x": {"$ref": {"op_id": "a", "pointer": "/present"}}},
            input_types={"x": "null"},
        )
        plan = self.planner.plan(make_task([a, b]))
        outcomes = {"a": accepted_outcome("task-1", "a", 1, {"present": None})}
        resolved = resolve_inputs(plan, "b", outcomes)
        self.assertIn("x", resolved.values)
        self.assertIsNone(resolved.values["x"])
        outcomes_missing = {"a": accepted_outcome("task-1", "a", 1, {})}
        with self.assertRaises(InputError) as ctx:
            resolve_inputs(plan, "b", outcomes_missing)
        self.assertEqual(ctx.exception.code, "missing_path")
        self.assertEqual(ctx.exception.path, "/present")
        self.assertEqual(ctx.exception.source, OutputRef("a", "/present"))
        # null не проходит тип string.
        b_wrong = make_operation(
            "b",
            depends_on=("a",),
            inputs={"x": {"$ref": {"op_id": "a", "pointer": "/present"}}},
            input_types={"x": "string"},
        )
        plan_wrong = self.planner.plan(make_task([a, b_wrong]))
        with self.assertRaises(InputError) as ctx:
            resolve_inputs(plan_wrong, "b", outcomes)
        self.assertEqual(ctx.exception.code, "type_mismatch")
        self.assertEqual(ctx.exception.path, "/x")
        self.assertEqual(ctx.exception.source, OutputRef("a", "/present"))

    def test_type_mismatch_does_not_call_executor(self):
        class CountingExecutor:
            def __init__(self):
                self.calls = 0

            def execute(self, operation, prepared, env):
                self.calls += 1
                return ExecutionResult(
                    status="completed", value="ok", executor_version="stub-1"
                )

        def run_one(plan, op_id, outcomes, executor):
            resolved = resolve_inputs(plan, op_id, outcomes)
            operation = next(
                op for op in plan.task.operations if op.op_id == op_id
            )
            env = ExecutionEnv(
                workspace_ref=plan.task.workspace_ref,
                deadline_ns=plan.task.limits.deadline_ns,
            )
            return executor.execute(
                operation, PreparedInput(resolved=resolved), env
            )

        executor = CountingExecutor()
        valid_op = make_operation(
            "valid", inputs={"x": 1}, input_types={"x": "integer"}
        )
        valid_plan = self.planner.plan(make_task([valid_op]))
        candidate = run_one(valid_plan, "valid", {}, executor)
        self.assertEqual(candidate.status, "completed")
        self.assertEqual(executor.calls, 1)

        bad_op = make_operation(
            "bad", inputs={"x": "1"}, input_types={"x": "integer"}
        )
        bad_plan = self.planner.plan(make_task([bad_op]))
        with self.assertRaises(InputError) as ctx:
            run_one(bad_plan, "bad", {}, executor)
        self.assertEqual(ctx.exception.code, "type_mismatch")
        self.assertEqual(executor.calls, 1)

        # Тот же сценарий для missing_path из ссылки.
        a = make_operation("a")
        b = make_operation(
            "b",
            depends_on=("a",),
            inputs={"x": {"$ref": {"op_id": "a", "pointer": "/missing"}}},
            input_types={"x": "string"},
        )
        plan = self.planner.plan(make_task([a, b]))
        outcomes = {"a": accepted_outcome("task-1", "a", 1, {})}
        with self.assertRaises(InputError) as ctx:
            run_one(plan, "b", outcomes, executor)
        self.assertEqual(ctx.exception.code, "missing_path")
        self.assertEqual(executor.calls, 1)

    def test_all_substitutions_before_all_type_checks(self):
        source = make_operation("src")
        consumer = make_operation(
            "dst",
            depends_on=("src",),
            inputs={
                "a": "wrong",
                "b": {"$ref": {"op_id": "src", "pointer": "/missing"}},
            },
            input_types={"a": "integer", "b": "string"},
        )
        plan = self.planner.plan(make_task([source, consumer]))
        outcomes = {
            "src": accepted_outcome("task-1", "src", 1, {"present": "v"})
        }
        with self.assertRaises(InputError) as ctx:
            resolve_inputs(plan, "dst", outcomes)
        self.assertEqual(ctx.exception.code, "missing_path")
        self.assertEqual(ctx.exception.path, "/missing")

    def test_root_inputs_ref_rejected_defensively_in_resolver(self):
        from harness import ExecutionPlan

        op = make_operation(
            "a",
            inputs={"$ref": {"op_id": "a", "pointer": "/x"}},
            input_types={"$ref": "object"},
        )
        plan = ExecutionPlan(task=make_task([op]))
        with self.assertRaises(InputError) as ctx:
            resolve_inputs(plan, "a", {})
        self.assertEqual(ctx.exception.code, "invalid_ref")
        self.assertEqual(ctx.exception.op_id, "a")
        self.assertEqual(ctx.exception.path, "")

    def test_composed_depth_up_to_2_max_depth(self):
        def nested(depth):
            value = 1
            for _ in range(depth):
                value = {"k": value}
            return value

        def nested_ref(levels, target):
            node = {"$ref": {"op_id": target, "pointer": ""}}
            for _ in range(levels):
                node = {"k": node}
            return node

        levels_input = 88
        src = make_operation("src")
        dst = make_operation(
            "dst",
            depends_on=("src",),
            inputs={"x": nested_ref(levels_input, "src")},
            input_types={"x": "object"},
        )
        plan = self.planner.plan(make_task([src, dst]))
        source_value = nested(95)
        outcomes = {
            "src": accepted_outcome("task-1", "src", 7, source_value)
        }
        resolved = resolve_inputs(plan, "dst", outcomes)
        expected_loc = "/x" + "/k" * levels_input
        self.assertEqual(
            dict(resolved.provenance),
            {expected_loc: Origin(OutputRef("src", ""), 7)},
        )
        node = resolved.values["x"]
        for _ in range(levels_input):
            node = node["k"]
        for _ in range(95):
            node = node["k"]
        self.assertEqual(node, 1)
        projected = to_json_value(
            resolved.values, max_depth=2 * MAX_DEPTH
        )
        self.assertIsInstance(projected, dict)
        text = canonical_json(resolved.values)
        self.assertIsInstance(json.loads(text), dict)
        text.encode("utf-8")
        # Свыше 2 * MAX_DEPTH — типизированный отказ фиксации.
        with self.assertRaises(ContractError) as ctx:
            ResolvedInputs(
                values={"x": nested(200)}, provenance={}
            )
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "depth_limit")
        with self.assertRaises(ContractError) as ctx:
            canonical_json(nested(201))
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "depth_limit")

    def test_foreign_outcome_keys_rejected(self):
        a = make_operation("a")
        plan = self.planner.plan(make_task([a]))
        ready_outcomes = {
            "a": accepted_outcome("task-1", "a", 1, "v"),
            "ghost": OpOutcome("pending"),
        }
        with self.assertRaises(InputError) as ctx:
            resolve_inputs(plan, "a", ready_outcomes)
        self.assertEqual(ctx.exception.code, "invalid_outcome")
        ghost_accepted = {
            "a": accepted_outcome("task-1", "a", 1, "v"),
            "ghost": accepted_outcome("task-1", "ghost", 1, "g"),
        }
        with self.assertRaises(InputError) as ctx:
            resolve_inputs(plan, "a", ghost_accepted)
        self.assertEqual(ctx.exception.code, "invalid_outcome")
        only_plan_ops = {"a": accepted_outcome("task-1", "a", 1, "v")}
        resolved = resolve_inputs(plan, "a", only_plan_ops)
        self.assertEqual(dict(resolved.values), {})

    def test_readiness_and_source_errors(self):
        a = make_operation("a")
        b = make_operation(
            "b",
            depends_on=("a",),
            inputs={"x": {"$ref": {"op_id": "a", "pointer": "/x"}}},
            input_types={"x": "string"},
        )
        plan = self.planner.plan(make_task([a, b]))
        with self.assertRaises(InputError) as ctx:
            resolve_inputs(plan, "ghost", {})
        self.assertEqual(ctx.exception.code, "unknown_operation")
        # Нет записи или pending — не отказ.
        for outcomes in ({}, {"a": OpOutcome("pending")}):
            with self.assertRaises(InputError) as ctx:
                resolve_inputs(plan, "b", outcomes)
            self.assertEqual(ctx.exception.code, "source_pending")
        for status in ("rejected", "failed", "blocked", "skipped"):
            with self.assertRaises(InputError) as ctx:
                resolve_inputs(plan, "b", {"a": OpOutcome(status)})
            self.assertEqual(ctx.exception.code, "source_" + status)
        # Даже ребро только порядка блокирует при отказе.
        order_only = make_operation("b", depends_on=("a",))
        plan_order = self.planner.plan(make_task([a, order_only]))
        with self.assertRaises(InputError) as ctx:
            resolve_inputs(plan_order, "b", {"a": OpOutcome("rejected")})
        self.assertEqual(ctx.exception.code, "source_rejected")
        # Порядок объявления зависимостей.
        c = make_operation("c")
        d = make_operation("d", depends_on=("a", "c"))
        plan_multi = self.planner.plan(make_task([a, c, d]))
        with self.assertRaises(InputError) as ctx:
            resolve_inputs(
                plan_multi,
                "d",
                {"a": OpOutcome("rejected"), "c": OpOutcome("pending")},
            )
        self.assertEqual(ctx.exception.code, "source_rejected")
        # Принятый источник и существующий путь проходят.
        outcomes = {"a": accepted_outcome("task-1", "a", 2, {"x": "v"})}
        resolved = resolve_inputs(plan, "b", outcomes)
        self.assertEqual(resolved.values["x"], "v")

    def test_invalid_outcome_wrappers_and_ids(self):
        a = make_operation("a")
        b = make_operation("b", depends_on=("a",))
        plan = self.planner.plan(make_task([a, b]))
        bad_maps = [
            [],
            {"a": "not-outcome"},
            {"a": {"status": "accepted"}},
            {"a": OpOutcome("accepted", accepted("other-task", "a", 1, "v"))},
            {"a": OpOutcome("accepted", accepted("task-1", "b", 1, "v"))},
            {"a": OpOutcome("accepted", accepted("task-1", "a", 0, "v"))},
            {"a": OpOutcome("accepted", accepted("task-1", "a", -1, "v"))},
        ]
        for outcomes in bad_maps:
            with self.assertRaises(InputError) as ctx:
                resolve_inputs(plan, "b", outcomes)
            self.assertEqual(ctx.exception.code, "invalid_outcome")

    def test_pointer_errors_carry_source_and_consumer(self):
        a = make_operation("a")
        b = make_operation(
            "b",
            depends_on=("a",),
            inputs={"x": {"$ref": {"op_id": "a", "pointer": "/arr/01"}}},
            input_types={"x": "string"},
        )
        plan = self.planner.plan(make_task([a, b]))
        outcomes = {"a": accepted_outcome("task-1", "a", 4, {"arr": ["u", "v"]})}
        with self.assertRaises(InputError) as ctx:
            resolve_inputs(plan, "b", outcomes)
        self.assertEqual(ctx.exception.code, "invalid_index")
        self.assertEqual(ctx.exception.op_id, "b")
        self.assertEqual(ctx.exception.path, "/arr/01")
        self.assertEqual(ctx.exception.source, OutputRef("a", "/arr/01"))

    def test_substituted_value_is_not_dereferenced_again(self):
        a = make_operation("a")
        # Строго валидная форма узла ссылки как данные источника: если бы
        # resolver разыменовывал подставленное повторно, был бы missing_path /x.
        source_value = {"$ref": {"op_id": "a", "pointer": "/x"}}
        b = make_operation(
            "b",
            depends_on=("a",),
            inputs={"x": {"$ref": {"op_id": "a", "pointer": ""}}},
            input_types={"x": "object"},
        )
        plan = self.planner.plan(make_task([a, b]))
        outcomes = {"a": accepted_outcome("task-1", "a", 1, source_value)}
        resolved = resolve_inputs(plan, "b", outcomes)
        self.assertEqual(resolved.values["x"], source_value)
        self.assertEqual(set(resolved.values["x"].keys()), {"$ref"})
        self.assertEqual(
            resolved.values["x"]["$ref"],
            {"op_id": "a", "pointer": "/x"},
        )
        self.assertEqual(
            dict(resolved.provenance),
            {"/x": Origin(OutputRef("a", ""), 1)},
        )

    def test_provenance_locations_and_two_uses(self):
        a = make_operation("a")
        b = make_operation(
            "b",
            depends_on=("a",),
            inputs={
                "file": {"$ref": {"op_id": "a", "pointer": "/path"}},
                "nested": {
                    "items": [
                        {"v": {"$ref": {"op_id": "a", "pointer": "/n"}}}
                    ]
                },
                "again": {"$ref": {"op_id": "a", "pointer": "/path"}},
                "a/b": {"$ref": {"op_id": "a", "pointer": "/path"}},
            },
            input_types={
                "file": "string",
                "nested": "object",
                "again": "string",
                "a/b": "string",
            },
        )
        plan = self.planner.plan(make_task([a, b]))
        outcomes = {
            "a": accepted_outcome(
                "task-1", "a", 3, {"path": "docs/a.md", "n": "v"}
            )
        }
        resolved = resolve_inputs(plan, "b", outcomes)
        self.assertEqual(resolved.values["file"], "docs/a.md")
        self.assertEqual(resolved.values["again"], "docs/a.md")
        self.assertEqual(resolved.values["a/b"], "docs/a.md")
        self.assertEqual(
            resolved.values["nested"]["items"][0]["v"], "v"
        )
        self.assertEqual(
            dict(resolved.provenance),
            {
                "/file": Origin(OutputRef("a", "/path"), 3),
                "/nested/items/0/v": Origin(OutputRef("a", "/n"), 3),
                "/again": Origin(OutputRef("a", "/path"), 3),
                "/a~1b": Origin(OutputRef("a", "/path"), 3),
            },
        )

    def test_resolution_values_and_provenance_ignore_later_mutations(self):
        raw_inputs = {"literal": {"inner": [1]}}
        a = make_operation(
            "a", inputs=raw_inputs, input_types={"literal": "object"}
        )
        b = make_operation(
            "b",
            depends_on=("a",),
            inputs={"x": {"$ref": {"op_id": "a", "pointer": "/x"}}},
            input_types={"x": "array"},
        )
        plan = self.planner.plan(make_task([a, b]))
        raw_inputs["literal"]["inner"].append(2)
        candidate_value = {"x": [1, 2]}
        candidate = ExecutionResult(
            status="completed", value=candidate_value, executor_version="stub-1"
        )
        verdict = Verdict(
            accepted=True, status="accepted", verifier_version="verifier-1"
        )
        accepted_output = accept_output("task-1", "a", 1, candidate, verdict)
        candidate_value["x"].append(3)
        outcomes = {"a": OpOutcome("accepted", accepted_output)}
        resolved_a = resolve_inputs(plan, "a", outcomes)
        resolved_b = resolve_inputs(plan, "b", outcomes)
        raw_inputs["literal"]["inner"].append(3)
        self.assertEqual(resolved_a.values["literal"]["inner"], (1,))
        self.assertEqual(resolved_b.values["x"], (1, 2))
        self.assertEqual(
            resolved_b.provenance["/x"],
            Origin(OutputRef("a", "/x"), 1),
        )
        with self.assertRaises(TypeError):
            resolved_b.values["x"] = ()
        with self.assertRaises(TypeError):
            resolved_b.provenance["/y"] = Origin(OutputRef("a", ""), 1)


class AcceptOutputTests(unittest.TestCase):
    def setUp(self):
        self.completed = ExecutionResult(
            status="completed", value={"x": 1}, executor_version="stub-1"
        )
        self.accept_verdict = Verdict(
            accepted=True, status="accepted", verifier_version="verifier-1"
        )
        self.reject_verdict = Verdict(
            accepted=False, status="rejected", verifier_version="verifier-1"
        )

    def test_accept_output_success_and_freeze(self):
        output = accept_output(
            "task-1", "a", 2, self.completed, self.accept_verdict
        )
        self.assertIsInstance(output, AcceptedOutput)
        self.assertEqual(output.task_id, "task-1")
        self.assertEqual(output.op_id, "a")
        self.assertEqual(output.revision, 2)
        self.assertEqual(output.value, {"x": 1})
        with self.assertRaises(TypeError):
            output.value["x"] = 2

    def test_completed_is_not_acceptance(self):
        with self.assertRaises(ContractError) as ctx:
            accept_output("task-1", "a", 1, self.completed, self.reject_verdict)
        self.assertEqual(ctx.exception.code, "not_accepted")
        failed = ExecutionResult(
            status="error", value=None, executor_version="stub-1", error="e"
        )
        with self.assertRaises(ContractError) as ctx:
            accept_output("task-1", "a", 1, failed, self.accept_verdict)
        self.assertEqual(ctx.exception.code, "not_accepted")
        completed_null = ExecutionResult(
            status="completed", value=None, executor_version="stub-1"
        )
        output = accept_output(
            "task-1", "a", 1, completed_null, self.accept_verdict
        )
        self.assertIsNone(output.value)

    def test_id_and_revision_validation_order(self):
        for revision in (0, -1, True, 1.0, "1"):
            with self.assertRaises(ContractError) as ctx:
                accept_output(
                    "task-1", "a", revision, self.completed, self.accept_verdict
                )
            self.assertEqual(ctx.exception.code, "invalid_outcome")
        for task_id, op_id in (("", "a"), ("  ", "a"), ("task-1", ""), ("task-1", " ")):
            with self.assertRaises(ContractError) as ctx:
                accept_output(
                    task_id, op_id, 1, self.completed, self.accept_verdict
                )
            self.assertEqual(ctx.exception.code, "invalid_outcome")
        # not_accepted проверяется раньше invalid_outcome.
        with self.assertRaises(ContractError) as ctx:
            accept_output("", "a", 0, self.completed, self.reject_verdict)
        self.assertEqual(ctx.exception.code, "not_accepted")


class BuildTaskResultTests(unittest.TestCase):
    def setUp(self):
        self.planner = StaticPlanner()

    def test_ready_uses_source_not_last_operation_and_preserves_revision(self):
        a = make_operation("a")
        b = make_operation("b", depends_on=("a",))
        c = make_operation("c", depends_on=("b",))
        task = make_task(
            [a, b, c], result_ref=OutputRef("b", "/data/items/1")
        )
        plan = self.planner.plan(task)
        outcomes = {
            "a": accepted_outcome("task-1", "a", 1, {}),
            "b": accepted_outcome(
                "task-1", "b", 2, {"data": {"items": [10, 20]}}
            ),
            "c": accepted_outcome("task-1", "c", 3, True),
        }
        result = build_task_result(plan, outcomes)
        self.assertEqual(result.task_id, "task-1")
        self.assertEqual(result.status, "ready")
        self.assertEqual(result.source, OutputRef("b", "/data/items/1"))
        self.assertEqual(result.revision, 2)
        self.assertEqual(result.value, 20)
        self.assertIsNone(result.error)

    def test_ready_with_null_selected_value(self):
        a = make_operation("a")
        plan = self.planner.plan(
            make_task([a], result_ref=OutputRef("a", "/x"))
        )
        outcomes = {
            "a": accepted_outcome("task-1", "a", 5, {"x": None}),
        }
        result = build_task_result(plan, outcomes)
        self.assertEqual(result.status, "ready")
        self.assertIsNone(result.value)
        self.assertEqual(result.revision, 5)

    def test_path_error_projects_failed_with_source_revision(self):
        a = make_operation("a")
        b = make_operation("b", depends_on=("a",))
        plan = self.planner.plan(
            make_task(
                [a, b],
                result_ref=OutputRef("a", "/missing"),
            )
        )
        outcomes = {
            "a": accepted_outcome("task-1", "a", 2, {"arr": [1]}),
            "b": OpOutcome("rejected"),
        }
        result = build_task_result(plan, outcomes)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error, "missing_path")
        self.assertEqual(result.revision, 2)
        self.assertIsNone(result.value)
        self.assertEqual(result.source, OutputRef("a", "/missing"))

        plan_index = self.planner.plan(
            make_task([a], result_ref=OutputRef("a", "/arr/01"))
        )
        result_index = build_task_result(
            plan_index,
            {"a": accepted_outcome("task-1", "a", 2, {"arr": [1]})},
        )
        self.assertEqual(result_index.status, "failed")
        self.assertEqual(result_index.error, "invalid_index")
        self.assertEqual(result_index.revision, 2)

    def test_non_accepted_source_status_is_transferred(self):
        a = make_operation("a")
        b = make_operation("b")
        plan = self.planner.plan(
            make_task([a, b], result_ref=OutputRef("a", ""))
        )
        for status in ("rejected", "failed", "blocked", "skipped"):
            outcomes = {
                "a": OpOutcome(status),
                "b": accepted_outcome("task-1", "b", 1, "other"),
            }
            result = build_task_result(plan, outcomes)
            self.assertEqual(result.status, status)
            self.assertEqual(result.revision, None)
            self.assertIsNone(result.value)
            self.assertEqual(result.error, "source_" + status)
            self.assertEqual(result.source, OutputRef("a", ""))

    def test_foreign_outcome_keys_rejected_even_with_ready_source(self):
        a = make_operation("a")
        plan = self.planner.plan(make_task([a]))
        ready = accepted_outcome("task-1", "a", 1, "v")
        for extra in (
            OpOutcome("pending"),
            accepted_outcome("task-1", "ghost", 1, "g"),
            OpOutcome("rejected"),
        ):
            with self.assertRaises(ContractError) as ctx:
                build_task_result(plan, {"a": ready, "ghost": extra})
            self.assertEqual(ctx.exception.code, "invalid_outcome")
        result = build_task_result(plan, {"a": ready})
        self.assertEqual(result.status, "ready")
        self.assertEqual(result.value, "v")

    def test_completeness_pending_and_outcome_validation(self):
        a = make_operation("a")
        b = make_operation("b")
        plan = self.planner.plan(
            make_task([a, b], result_ref=OutputRef("a", ""))
        )
        with self.assertRaises(ContractError) as ctx:
            build_task_result(plan, {})
        self.assertEqual(ctx.exception.code, "incomplete_task")
        with self.assertRaises(ContractError) as ctx:
            build_task_result(
                plan, {"a": accepted_outcome("task-1", "a", 1, "v")}
            )
        self.assertEqual(ctx.exception.code, "incomplete_task")
        with self.assertRaises(ContractError) as ctx:
            build_task_result(
                plan,
                {
                    "a": accepted_outcome("task-1", "a", 1, "v"),
                    "b": OpOutcome("pending"),
                },
            )
        self.assertEqual(ctx.exception.code, "incomplete_task")
        bad_maps = [
            [],
            {"a": "not-outcome", "b": OpOutcome("rejected")},
            {
                "a": OpOutcome(
                    "accepted", accepted("other-task", "a", 1, "v")
                ),
                "b": OpOutcome("rejected"),
            },
            {
                "a": OpOutcome(
                    "accepted", accepted("task-1", "b", 1, "v")
                ),
                "b": OpOutcome("rejected"),
            },
            {
                "a": OpOutcome(
                    "accepted", accepted("task-1", "a", 0, "v")
                ),
                "b": OpOutcome("rejected"),
            },
        ]
        for outcomes in bad_maps:
            with self.assertRaises(ContractError) as ctx:
                build_task_result(plan, outcomes)
            self.assertEqual(ctx.exception.code, "invalid_outcome")


if __name__ == "__main__":
    unittest.main()
