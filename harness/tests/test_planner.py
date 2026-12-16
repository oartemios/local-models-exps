import unittest

from harness import (
    AcceptedOutput,
    ContractError,
    ExecutionPlan,
    Limits,
    OpOutcome,
    OutputRef,
    PlanError,
    RetryPolicy,
    StaticPlanner,
    build_task_result,
    resolve_inputs,
)
from harness.tests.helpers import make_operation, make_task


class PlannerHelpers(unittest.TestCase):
    def setUp(self):
        self.planner = StaticPlanner()

    def assertPlanError(self, task, code, op_id=None):
        with self.assertRaises(PlanError) as ctx:
            self.planner.plan(task)
        self.assertEqual(ctx.exception.code, code)
        if op_id is not None:
            self.assertEqual(ctx.exception.op_id, op_id)
        return ctx.exception


class BasicPlanTests(PlannerHelpers):
    def test_linear_plan_preserves_order(self):
        a = make_operation("a")
        b = make_operation("b", depends_on=("a",))
        c = make_operation("c", depends_on=("b",))
        task = make_task([a, b, c], result_ref=OutputRef("c", ""))
        plan = self.planner.plan(task)
        self.assertIsInstance(plan, ExecutionPlan)
        self.assertIs(plan.task, task)
        self.assertEqual(
            [op.op_id for op in plan.task.operations], ["a", "b", "c"]
        )

    def test_independent_operations_valid_and_branch_continues(self):
        a = make_operation("a")
        b = make_operation("b")
        task = make_task([a, b], result_ref=OutputRef("b", ""))
        plan = self.planner.plan(task)
        a_output = OpOutcome("rejected")
        b_output = OpOutcome(
            "accepted",
            AcceptedOutput("task-1", "b", 1, "done"),
        )
        outcomes = {"a": a_output, "b": b_output}
        resolved = resolve_inputs(plan, "b", outcomes)
        self.assertEqual(dict(resolved.values), {})
        result = build_task_result(plan, outcomes)
        self.assertEqual(result.status, "ready")
        self.assertEqual(result.value, "done")

    def test_result_ref_is_not_a_dependency(self):
        a = make_operation("a")
        b = make_operation("b")
        plan = self.planner.plan(make_task([a, b], result_ref=OutputRef("a", "")))
        self.assertEqual([op.op_id for op in plan.task.operations], ["a", "b"])
        # Синтаксис pointer проверяется, наличие пути — нет.
        plan = self.planner.plan(
            make_task([a, b], result_ref=OutputRef("b", "/missing/path"))
        )
        self.assertEqual(plan.task.result_ref.pointer, "/missing/path")


class StructuralAndPhaseTwoTests(PlannerHelpers):
    def test_schema_version(self):
        op = make_operation("a")
        self.assertPlanError(make_task([op], schema_version=2), "unsupported_version")
        with self.assertRaises(ContractError) as ctx:
            make_task([op], schema_version=True)
        self.assertEqual(ctx.exception.code, "invalid_shape")

    def test_invalid_ref_shape_for_python_input(self):
        bad_inputs = [
            {"file": {"$ref": {"op_id": "a"}}},
            {"file": {"$ref": {"op_id": "a", "pointer": "", "extra": 1}}},
            {"file": {"$ref": {"op_id": "a", "pointer": ""}, "other": 1}},
            {"file": [{"$ref": {"op_id": "a", "pointer": 1}}]},
        ]
        for inputs in bad_inputs:
            op = make_operation(
                "a",
                inputs=inputs,
                input_types={key: "object" for key in inputs},
            )
            self.assertPlanError(make_task([op]), "invalid_ref", "a")

    def test_root_inputs_ref_rejected_in_python_and_nested_allowed(self):
        root_ref = make_operation(
            "a",
            inputs={"$ref": {"op_id": "a", "pointer": "/x"}},
            input_types={"$ref": "object"},
        )
        self.assertPlanError(make_task([root_ref]), "invalid_ref", "a")
        a = make_operation("a")
        nested = make_operation(
            "b",
            depends_on=("a",),
            inputs={
                "wrapper": {
                    "inner": [{"$ref": {"op_id": "a", "pointer": ""}}]
                }
            },
            input_types={"wrapper": "object"},
        )
        plan = self.planner.plan(make_task([a, nested]))
        self.assertEqual(
            [op.op_id for op in plan.task.operations], ["a", "b"]
        )

    def test_ref_node_depth_agrees_with_freeze(self):
        def nested_ref(levels, target):
            node = {"$ref": {"op_id": target, "pointer": ""}}
            for _ in range(levels):
                node = {"k": node}
            return node

        a = make_operation("a")
        b = make_operation(
            "b",
            depends_on=("a",),
            inputs={"x": nested_ref(97, "a")},
            input_types={"x": "object"},
        )
        # Корень + 97 обёрток + узел $ref + inner = 100 ровно: проходит.
        plan = self.planner.plan(make_task([a, b]))
        self.assertEqual(
            [op.op_id for op in plan.task.operations], ["a", "b"]
        )
        # Уровнем глубже — отказ фиксации при конструировании (freeze авторитетен).
        with self.assertRaises(ContractError) as ctx:
            make_operation(
                "b",
                depends_on=("a",),
                inputs={"x": nested_ref(98, "a")},
                input_types={"x": "object"},
            )
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "depth_limit")

    def test_task_fields_empty_after_strip(self):
        op = make_operation("a")
        for field in ("task_id", "goal", "workspace_ref"):
            self.assertPlanError(make_task([op], **{field: "   "}), "invalid_task")
            self.assertPlanError(make_task([op], **{field: ""}), "invalid_task")

    def test_empty_plan(self):
        task = make_task([], result_ref=OutputRef("a", ""))
        self.assertPlanError(task, "empty_plan")

    def test_limits_task(self):
        op = make_operation("a")
        self.assertPlanError(
            make_task([op], limits=Limits(0, 1)), "invalid_limits"
        )
        self.assertPlanError(
            make_task([op], limits=Limits(-5, 1)), "invalid_limits"
        )
        self.assertPlanError(
            make_task([op], limits=Limits(10, 0)), "invalid_limits"
        )
        with self.assertRaises(ContractError) as ctx:
            Limits(True, 1)
        self.assertEqual(ctx.exception.code, "invalid_shape")

    def test_op_id_checks_and_duplicates(self):
        for bad_id in ("", "   "):
            op = make_operation(bad_id)
            self.assertPlanError(make_task([op]), "invalid_op_id")
        a1 = make_operation("a")
        a2 = make_operation("a")
        self.assertPlanError(make_task([a1, a2]), "duplicate_op_id", "a")
        # Фаза 2 идёт раньше фазы 3.
        a3 = make_operation("a", kind="")
        self.assertPlanError(
            make_task([a1, a3], result_ref=OutputRef("a", "")),
            "duplicate_op_id",
            "a",
        )
        # invalid_task раньше empty_plan/limits.
        self.assertPlanError(
            make_task([], task_id=" ", result_ref=OutputRef("a", "")),
            "invalid_task",
        )


class PhaseThreeTests(PlannerHelpers):
    def test_operation_semantic_checks(self):
        self.assertPlanError(
            make_task([make_operation("a", kind="")]), "invalid_kind", "a"
        )
        self.assertPlanError(
            make_task([make_operation("a", kind="  ")]), "invalid_kind", "a"
        )
        custom = make_operation("a", kind="custom_kind")
        self.assertEqual(
            self.planner.plan(make_task([custom])).task.operations[0].kind,
            "custom_kind",
        )
        for bad in ("model", "CODE", ""):
            self.assertPlanError(
                make_task([make_operation("a", execution=bad)]),
                "invalid_execution",
                "a",
            )
        self.assertPlanError(
            make_task([make_operation("a", effect="mutate")]),
            "invalid_effect",
            "a",
        )
        for effect in ("write", "external"):
            self.assertPlanError(
                make_task([make_operation("a", effect=effect)]),
                "effect_forbidden",
                "a",
            )
        self.planner.plan(make_task([make_operation("a", effect="read")]))
        self.planner.plan(make_task([make_operation("a", effect="pure")]))
        self.assertPlanError(
            make_task([make_operation("a", verifier_id=" ")]),
            "invalid_verifier",
            "a",
        )
        self.assertPlanError(
            make_task([make_operation("a", limits=Limits(0, 1))]),
            "invalid_limits",
            "a",
        )
        self.assertPlanError(
            make_task([make_operation("a", limits=Limits(10, 0))]),
            "invalid_limits",
            "a",
        )
        for attempts in (0, 2, -1):
            self.assertPlanError(
                make_task(
                    [make_operation("a", retry_policy=RetryPolicy(attempts))]
                ),
                "invalid_retry",
                "a",
            )
        with self.assertRaises(ContractError) as ctx:
            RetryPolicy(True)
        self.assertEqual(ctx.exception.code, "invalid_shape")

    def test_input_keys_types_and_duplicate_dependencies(self):
        self.assertPlanError(
            make_task(
                [
                    make_operation(
                        "a", inputs={"x": 1}, input_types={}
                    )
                ]
            ),
            "input_keys_mismatch",
            "a",
        )
        self.assertPlanError(
            make_task(
                [
                    make_operation(
                        "a", inputs={}, input_types={"x": "string"}
                    )
                ]
            ),
            "input_keys_mismatch",
            "a",
        )
        bad_specs = [
            "unknown",
            (),
            ("string", "string"),
            ("string", "bad"),
            5,
        ]
        for spec in bad_specs:
            op = make_operation(
                "a", inputs={"x": 1}, input_types={"x": spec}
            )
            self.assertPlanError(make_task([op]), "invalid_type_spec", "a")
        good = make_operation(
            "a",
            inputs={"x": 1, "y": None},
            input_types={"x": "integer", "y": ("string", "null")},
        )
        self.planner.plan(make_task([good]))
        good_spec = make_operation(
            "a",
            inputs={"x": "s"},
            input_types={"x": ("string", "null")},
        )
        self.planner.plan(make_task([good_spec]))
        a = make_operation("a")
        b = make_operation("b", depends_on=("a", "a"))
        self.assertPlanError(make_task([a, b]), "duplicate_dependency", "b")

    def test_first_error_order_in_phase(self):
        op1 = make_operation("a", execution="bad")
        op2 = make_operation("b", kind="")
        self.assertPlanError(make_task([op1, op2]), "invalid_execution", "a")
        op = make_operation("a", kind="", execution="bad")
        self.assertPlanError(make_task([op]), "invalid_kind", "a")


class DeepGraphTests(PlannerHelpers):
    def test_long_forward_chain_reports_forward_dependency(self):
        count = 1500
        ops = [
            make_operation(
                "op" + str(i), depends_on=("op" + str(i + 1),)
            )
            for i in range(count - 1)
        ]
        ops.append(make_operation("op" + str(count - 1)))
        task = make_task(ops, result_ref=OutputRef("op0", ""))
        self.assertPlanError(task, "forward_dependency", "op0")

    def test_long_closed_chain_reports_cycle(self):
        count = 1500
        ops = [
            make_operation(
                "op" + str(i), depends_on=("op" + str(i + 1),)
            )
            for i in range(count - 1)
        ]
        ops.append(
            make_operation("op" + str(count - 1), depends_on=("op0",))
        )
        task = make_task(ops, result_ref=OutputRef("op0", ""))
        self.assertPlanError(task, "cycle")

    def test_long_valid_chain_is_accepted(self):
        count = 1500
        ops = [make_operation("op0")]
        for i in range(1, count):
            ops.append(
                make_operation(
                    "op" + str(i), depends_on=("op" + str(i - 1),)
                )
            )
        task = make_task(ops, result_ref=OutputRef("op1499", ""))
        plan = self.planner.plan(task)
        self.assertEqual(len(plan.task.operations), count)
        self.assertEqual(plan.task.operations[0].op_id, "op0")
        self.assertEqual(plan.task.operations[-1].op_id, "op1499")


class PhaseFourToSixTests(PlannerHelpers):
    def test_unknown_dependency_and_references(self):
        b = make_operation("b", depends_on=("ghost",))
        self.assertPlanError(
            make_task([make_operation("a"), b]), "unknown_dependency", "b"
        )
        ref = {"$ref": {"op_id": "ghost", "pointer": ""}}
        op = make_operation(
            "a", inputs={"x": ref}, input_types={"x": "string"}
        )
        self.assertPlanError(make_task([op]), "unknown_operation", "a")
        a = make_operation("a")
        b = make_operation(
            "b",
            depends_on=("a",),
            inputs={"x": {"$ref": {"op_id": "a", "pointer": "bad"}}},
            input_types={"x": "string"},
        )
        self.assertPlanError(make_task([a, b]), "invalid_pointer", "b")
        self.assertPlanError(
            make_task([a], result_ref=OutputRef("ghost", "")),
            "unknown_result_source",
        )
        self.assertPlanError(
            make_task([a], result_ref=OutputRef("a", "bad")),
            "invalid_pointer",
        )
        # Неизвестная зависимость раньше входных ссылок в той же операции.
        op = make_operation(
            "b",
            depends_on=("ghost",),
            inputs={"x": ref},
            input_types={"x": "string"},
        )
        self.assertPlanError(
            make_task([make_operation("a"), op]), "unknown_dependency", "b"
        )
        # Входные ссылки раньше result_ref.
        op = make_operation(
            "a", inputs={"x": ref}, input_types={"x": "string"}
        )
        self.assertPlanError(
            make_task([op], result_ref=OutputRef("ghost", "")),
            "unknown_operation",
            "a",
        )
        # Синтаксис pointer проверяется только у объявленной операции.
        op = make_operation(
            "a",
            inputs={"x": {"$ref": {"op_id": "ghost", "pointer": "bad"}}},
            input_types={"x": "string"},
        )
        self.assertPlanError(make_task([op]), "unknown_operation", "a")

    def test_cycles_and_self_loop_before_forward_check(self):
        self_loop = make_operation("a", depends_on=("a",))
        self.assertPlanError(make_task([self_loop]), "cycle", "a")
        a = make_operation("a", depends_on=("b",))
        b = make_operation("b", depends_on=("a",))
        # Обе зависимости опережающие, но цикл диагностируется раньше.
        self.assertPlanError(
            make_task([a, b], result_ref=OutputRef("a", "")), "cycle"
        )
        a = make_operation("a", depends_on=("b",))
        b = make_operation("b", depends_on=("c",))
        c = make_operation("c", depends_on=("a",))
        self.assertPlanError(
            make_task([a, b, c], result_ref=OutputRef("a", "")), "cycle"
        )
        self_loop_with_ref = make_operation(
            "a",
            depends_on=("a",),
            inputs={"x": {"$ref": {"op_id": "a", "pointer": ""}}},
            input_types={"x": "string"},
        )
        self.assertPlanError(make_task([self_loop_with_ref]), "cycle", "a")

    def test_phase_four_before_cycle_and_result_ref_order(self):
        unknown = make_operation("a", depends_on=("ghost",))
        self_loop = make_operation("b", depends_on=("b",))
        self.assertPlanError(
            make_task([unknown, self_loop], result_ref=OutputRef("b", "")),
            "unknown_dependency",
            "a",
        )
        self.assertPlanError(
            make_task([self_loop], result_ref=OutputRef("ghost", "")),
            "unknown_result_source",
        )

    def test_error_code_and_message_are_stable(self):
        def observed(task):
            result = []
            for _ in range(2):
                with self.assertRaises(PlanError) as ctx:
                    self.planner.plan(task)
                result.append(
                    (
                        ctx.exception.code,
                        ctx.exception.op_id,
                        ctx.exception.path,
                        str(ctx.exception),
                    )
                )
            return result

        # Смешанные дефекты разных фаз и разный порядок операций:
        # фаза 3 находит invalid_kind раньше фазы 4 (unknown_dependency).
        bad_kind = make_operation("a", kind="")
        bad_dep = make_operation("b", depends_on=("ghost",))
        first = observed(make_task([bad_kind, bad_dep]))
        second = observed(make_task([bad_dep, bad_kind]))
        self.assertEqual(first[0], first[1])
        self.assertEqual(second[0], second[1])
        self.assertEqual(first[0], second[0])
        self.assertEqual(first[0][0], "invalid_kind")

        # Разный порядок вставки ключей: обход по Unicode даёт /a раньше /b.
        ref_a = {"$ref": {"op_id": "ghost_a", "pointer": ""}}
        ref_b = {"$ref": {"op_id": "ghost_b", "pointer": ""}}
        op_ab = make_operation(
            "a",
            inputs={"a": ref_a, "b": ref_b},
            input_types={"a": "string", "b": "string"},
        )
        op_ba = make_operation(
            "a",
            inputs={"b": ref_b, "a": ref_a},
            input_types={"b": "string", "a": "string"},
        )
        ref_first = observed(make_task([op_ab]))
        ref_second = observed(make_task([op_ba]))
        self.assertEqual(ref_first[0], ref_first[1])
        self.assertEqual(ref_first[0], ref_second[0])
        self.assertEqual(ref_first[0][0], "unknown_operation")
        self.assertEqual(ref_first[0][2], "/a")

    def test_forward_dependency(self):
        a = make_operation("a", depends_on=("b",))
        b = make_operation("b")
        self.assertPlanError(
            make_task([a, b], result_ref=OutputRef("a", "")),
            "forward_dependency",
            "a",
        )

    def test_forward_ref_and_not_predecessor(self):
        ref_b = {"$ref": {"op_id": "b", "pointer": ""}}
        a = make_operation(
            "a", inputs={"x": ref_b}, input_types={"x": "string"}
        )
        b = make_operation("b")
        self.assertPlanError(
            make_task([a, b], result_ref=OutputRef("b", "")), "forward_ref", "a"
        )
        self_ref = make_operation(
            "a",
            inputs={"x": {"$ref": {"op_id": "a", "pointer": ""}}},
            input_types={"x": "string"},
        )
        self.assertPlanError(make_task([self_ref]), "forward_ref", "a")

        a = make_operation("a")
        b = make_operation("b", depends_on=("a",))
        c = make_operation(
            "c",
            depends_on=("b",),
            inputs={"x": {"$ref": {"op_id": "a", "pointer": ""}}},
            input_types={"x": "string"},
        )
        # Только транзитивный предшественник — недостаточно.
        self.assertPlanError(
            make_task([a, b, c], result_ref=OutputRef("c", "")),
            "not_predecessor",
            "c",
        )
        earlier = make_operation("a")
        consumer = make_operation(
            "b",
            inputs={"x": {"$ref": {"op_id": "a", "pointer": ""}}},
            input_types={"x": "string"},
        )
        # Объявленная, но не входящая в depends_on, ранняя операция.
        self.assertPlanError(
            make_task([earlier, consumer], result_ref=OutputRef("b", "")),
            "not_predecessor",
            "b",
        )
        direct = make_operation(
            "b",
            depends_on=("a",),
            inputs={"x": {"$ref": {"op_id": "a", "pointer": ""}}},
            input_types={"x": "string"},
        )
        self.planner.plan(
            make_task([earlier, direct], result_ref=OutputRef("b", ""))
        )


if __name__ == "__main__":
    unittest.main()
