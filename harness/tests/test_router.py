"""Тесты минимального статического router W2."""

import unittest

from harness import (
    ContractError,
    RouteDecision,
    RouteError,
    StateView,
    StaticRouter,
)
from harness.tests.helpers import make_operation

STATE = StateView(task_id="task-1", revision=1)
ALL_EXECUTORS = frozenset({"code", "tool", "llm"})
ALL_BACKENDS = frozenset({"primary"})


class RouterTests(unittest.TestCase):
    def make_router(
        self,
        executors=ALL_EXECUTORS,
        backends=ALL_BACKENDS,
        policy_id="static-w",
        policy_version="1",
    ):
        return StaticRouter(
            executors,
            backends,
            policy_id=policy_id,
            policy_version=policy_version,
        )

    def test_llm_route_and_code_tool_routes(self):
        router = self.make_router()
        llm = router.route(
            make_operation("find_file", kind="context", execution="llm"),
            STATE,
        )
        self.assertEqual(llm.executor_kind, "llm")
        self.assertEqual(llm.executor_ref, "llm")
        self.assertEqual(llm.backend_ref, "primary")
        self.assertEqual(llm.policy_id, "static-w")
        self.assertEqual(llm.policy_version, "1")
        self.assertEqual(llm.reason, "static_w_llm")
        self.assertIsNone(llm.fallback_ref)

        code = router.route(
            make_operation("check_structure", kind="verify", execution="code"),
            STATE,
        )
        self.assertEqual(code.executor_kind, "code")
        self.assertEqual(code.executor_ref, "code")
        self.assertIsNone(code.backend_ref)
        self.assertEqual(code.policy_id, "static-w")
        self.assertEqual(code.policy_version, "1")
        self.assertEqual(code.reason, "static_w_code")
        self.assertIsNone(code.fallback_ref)

        tool = router.route(
            make_operation("tool_op", kind="tool", execution="tool"),
            STATE,
        )
        self.assertEqual(tool.executor_kind, "tool")
        self.assertEqual(tool.executor_ref, "tool")
        self.assertIsNone(tool.backend_ref)
        self.assertEqual(tool.reason, "static_w_tool")
        self.assertIsNone(tool.fallback_ref)

    def test_custom_policy(self):
        router = self.make_router(
            backends={"primary"},
            policy_id="custom-w",
            policy_version="7",
        )
        decision = router.route(
            make_operation("a", kind="extract", execution="llm"), STATE
        )
        self.assertEqual(decision.executor_kind, "llm")
        self.assertEqual(decision.executor_ref, "llm")
        self.assertEqual(decision.backend_ref, "primary")
        self.assertEqual(decision.policy_id, "custom-w")
        self.assertEqual(decision.policy_version, "7")
        self.assertEqual(decision.reason, "static_w_llm")

    def test_llm_requires_primary_backend(self):
        # Наличие только fast не даёт скрытой подмены роли: unavailable.
        router = self.make_router(backends={"fast"})
        with self.assertRaises(RouteError) as ctx:
            router.route(
                make_operation("a", kind="extract", execution="llm"), STATE
            )
        self.assertEqual(ctx.exception.code, "unavailable")
        self.assertEqual(ctx.exception.op_id, "a")

    def test_kind_does_not_select_execution(self):
        router = self.make_router()
        cases = (
            ("verify", "code", "code"),
            ("context", "llm", "llm"),
            ("extract", "tool", "tool"),
            ("llm", "code", "code"),
            ("code", "llm", "llm"),
        )
        for kind, execution, expected in cases:
            with self.subTest(kind=kind, execution=execution):
                decision = router.route(
                    make_operation("op", kind=kind, execution=execution), STATE
                )
                self.assertEqual(decision.executor_kind, expected)
                self.assertEqual(decision.executor_ref, expected)
                self.assertEqual(decision.reason, "static_w_" + expected)
                if expected == "llm":
                    self.assertEqual(decision.backend_ref, "primary")
                else:
                    self.assertIsNone(decision.backend_ref)

    def test_unavailable_is_explicit(self):
        # Нет исполнителя llm.
        router = self.make_router(executors={"code", "tool"})
        with self.assertRaises(RouteError) as ctx:
            router.route(
                make_operation("find_file", execution="llm"), STATE
            )
        self.assertEqual(ctx.exception.code, "unavailable")
        self.assertEqual(ctx.exception.op_id, "find_file")
        self.assertEqual(
            str(ctx.exception),
            "route_error code=unavailable op_id=find_file",
        )

        # Нет логической роли llm.
        router = self.make_router(backends=set())
        with self.assertRaises(RouteError) as ctx:
            router.route(make_operation("a", execution="llm"), STATE)
        self.assertEqual(ctx.exception.code, "unavailable")
        self.assertEqual(ctx.exception.op_id, "a")

        # Нет исполнителя code / tool.
        for execution in ("code", "tool"):
            with self.subTest(execution=execution):
                router = self.make_router(
                    executors=ALL_EXECUTORS - {execution}
                )
                with self.assertRaises(RouteError) as ctx:
                    router.route(
                        make_operation("op-" + execution, execution=execution),
                        STATE,
                    )
                self.assertEqual(ctx.exception.code, "unavailable")
                self.assertEqual(
                    ctx.exception.op_id, "op-" + execution
                )

        # Неизвестный способ исполнения защитно даёт unavailable.
        router = self.make_router()
        with self.assertRaises(RouteError) as ctx:
            router.route(
                make_operation("odd", execution="bogus"), STATE
            )
        self.assertEqual(ctx.exception.code, "unavailable")
        self.assertEqual(ctx.exception.op_id, "odd")

    def test_route_decision_invariants_and_no_fallback(self):
        router = self.make_router()
        decisions = [
            router.route(
                make_operation("a", execution="llm"), STATE
            ),
            router.route(
                make_operation("b", execution="code"), STATE
            ),
            router.route(
                make_operation("c", execution="tool"), STATE
            ),
        ]
        for decision in decisions:
            self.assertIsInstance(decision, RouteDecision)
            self.assertIsNone(decision.fallback_ref)
            if decision.executor_kind == "llm":
                self.assertIsInstance(decision.backend_ref, str)
                self.assertTrue(decision.backend_ref.strip())
            else:
                self.assertIsNone(decision.backend_ref)

        # fallback в основном W/X запрещён контрактом RouteDecision.
        with self.assertRaises(ContractError) as ctx:
            RouteDecision(
                executor_kind="code",
                executor_ref="code",
                policy_id="p",
                policy_version="1",
                reason="r",
                backend_ref=None,
                fallback_ref="backup",
            )
        self.assertEqual(ctx.exception.code, "fallback_forbidden")
        # Инвариант backend_ref: llm требует роль, code/tool её не допускает.
        with self.assertRaises(ContractError) as ctx:
            RouteDecision(
                executor_kind="llm",
                executor_ref="llm",
                policy_id="p",
                policy_version="1",
                reason="r",
                backend_ref=None,
            )
        self.assertEqual(ctx.exception.code, "invalid_backend_ref")
        with self.assertRaises(ContractError) as ctx:
            RouteDecision(
                executor_kind="code",
                executor_ref="code",
                policy_id="p",
                policy_version="1",
                reason="r",
                backend_ref="primary",
            )
        self.assertEqual(ctx.exception.code, "invalid_backend_ref")


if __name__ == "__main__":
    unittest.main()
