"""Тесты последовательного Runtime W2 на детерминированных заглушках."""

import errno
import json
import os
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path
from unittest import mock

from harness import (
    AttemptRecord,
    ContractError,
    ExecutionPlan,
    ExecutionResult,
    ExecutionScope,
    Limits,
    OpOutcome,
    Origin,
    OutputRef,
    PlanError,
    RouteDecision,
    RouteError,
    StateChanges,
    StateError,
    StateStore,
    StaticRouter,
    SystemClock,
    Runtime,
    TaskLease,
    TaskResult,
    Verdict,
    resolve_inputs,
    task_from_json,
)
from harness.tests.helpers import make_operation, make_task
from harness.tests.test_mvp_flow import (
    MVP_TASK_JSON,
    FileInManifestVerifier,
    JsonSchemaVerifier,
    StructureVerifier,
)


class ManualClock:
    """Детерминированные часы для deadline-тестов без реальных задержек."""

    def __init__(self, start: int = 0):
        self._now = start

    def monotonic_ns(self) -> int:
        return self._now

    def advance(self, ns: int) -> None:
        self._now += ns


class RecordingExecutor:
    """Заглушка исполнителя: фиксирует вызовы и вызывает responder."""

    def __init__(self, responder):
        self._responder = responder
        self.calls = []

    def execute(self, operation, prepared, env):
        self.calls.append(
            {
                "operation": operation,
                "prepared": prepared,
                "env": env,
            }
        )
        return self._responder(operation, prepared, env)


class RecordingVerifier:
    """Заглушка верификатора: фиксирует вызовы и возвращает заданный вердикт."""

    def __init__(self, accepted=True):
        self._accepted = accepted
        self.calls = []

    def verify(self, operation, candidate, state):
        self.calls.append(
            {
                "operation": operation,
                "candidate": candidate,
                "state": state,
            }
        )
        if callable(self._accepted):
            ok = self._accepted(operation, candidate, state)
        else:
            ok = self._accepted
        return Verdict(
            accepted=ok,
            status="accepted" if ok else "rejected",
            verifier_version="verifier-test-1",
        )


def completed(value, version="stub-1"):
    return ExecutionResult(
        status="completed", value=value, executor_version=version
    )


def build_mvp_task(task_id="kb-instruction-001"):
    data = json.loads(MVP_TASK_JSON)
    data["task_id"] = task_id
    return task_from_json(json.dumps(data, ensure_ascii=False))


class MandatoryBranchChecker:
    """Внешний checker: читает TaskResult и обязательные ветви state.ops."""

    def __init__(self, mandatory_op_ids):
        self.mandatory_op_ids = tuple(mandatory_op_ids)
        self.received = None
        self.ok = None

    def check(self, result, state):
        self.received = result.value
        payload = result.value
        value_ok = (
            isinstance(payload, Mapping)
            and "instruction" in payload
            and "deadline" in payload
            and not isinstance(payload, bool)
        )
        branches_ok = all(
            state.ops[op_id].status == "accepted"
            for op_id in self.mandatory_op_ids
        )
        self.ok = result.status == "ready" and value_ok and branches_ok
        return self.ok


class WrongKindRouter:
    """Некорректный router для проверки fail-closed execution_mismatch."""

    def route(self, operation, state):
        return RouteDecision(
            executor_kind="code",
            executor_ref="code",
            policy_id="stub-policy",
            policy_version="1",
            reason="wrong_kind",
        )


class _TamperingLease:
    """Обёртка lease, портящая возвращаемый снимок (только для теста)."""

    def __init__(self, lease, tamper):
        self._lease = lease
        self._tamper = tamper

    def __enter__(self):
        self._lease.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        return self._lease.__exit__(exc_type, exc, tb)

    @property
    def token(self):
        return self._lease.token

    def state(self):
        return self._lease.state()

    def release(self):
        self._lease.release()

    def record_attempt(self, record):
        return self._lease.record_attempt(record)

    def commit(self, expected_revision, changes, pre_replace_guard=None):
        new_state = self._lease.commit(
            expected_revision,
            changes,
            pre_replace_guard=pre_replace_guard,
        )
        if self._tamper is not None and changes.ops:
            ops = dict(new_state.ops)
            self._tamper(ops)
            object.__setattr__(new_state, "ops", ops)
        return new_state


class TamperingStore(StateStore):
    """StateStore, намеренно портящий снимок для fail-closed теста."""

    def __init__(self, root):
        super().__init__(root)
        self.tamper = None

    def lease(self, scope, task_id):
        return _TamperingLease(
            super().lease(scope, task_id), self.tamper
        )


class _SerializationFailingLease(TaskLease):
    """Lease, чей commit после проверок имитирует отказ сериализатора."""

    def _serialize_state(self, state):
        raise ContractError("serialization_failed")


class SerializationFailingStore(StateStore):
    def _make_lease(self, scope, task_id, token, lock_path):
        return _SerializationFailingLease(
            self, scope, task_id, token, lock_path
        )


class _JournalFailAfterCommitLease(TaskLease):
    """Lease, чей record_attempt падает после настоящего commit снимка."""

    def record_attempt(self, record):
        raise StateError("journal_write_failed", "journal")


class JournalFailAfterCommitStore(StateStore):
    def _make_lease(self, scope, task_id, token, lock_path):
        return _JournalFailAfterCommitLease(
            self, scope, task_id, token, lock_path
        )


class _ErrorRecordFailingLease(TaskLease):
    """Lease: запись error-финализации падает StateError("lease_lost")."""

    def record_attempt(self, record):
        if record.status == "error":
            self._store.error_record_calls += 1
            raise StateError("lease_lost")
        return super().record_attempt(record)


class ErrorRecordFailingStore(StateStore):
    def __init__(self, root):
        super().__init__(root)
        self.error_record_calls = 0

    def _make_lease(self, scope, task_id, token, lock_path):
        return _ErrorRecordFailingLease(
            self, scope, task_id, token, lock_path
        )


class _FailedCommitAndErrorRecordLease(_ErrorRecordFailingLease):
    """Lease: commit failed-операции бросает StateError, error-запись — тоже."""

    def commit(self, expected_revision, changes, pre_replace_guard=None):
        if any(
            outcome.status == "failed"
            for outcome in changes.ops.values()
        ):
            raise StateError("revision_conflict", "revision")
        return super().commit(
            expected_revision, changes, pre_replace_guard=pre_replace_guard
        )


class FailedCommitAndErrorRecordStore(ErrorRecordFailingStore):
    def _make_lease(self, scope, task_id, token, lock_path):
        return _FailedCommitAndErrorRecordLease(
            self, scope, task_id, token, lock_path
        )


class RaisingRouter:
    def route(self, operation, state):
        raise RuntimeError("router boom")


class AdvancingRouter:
    def __init__(self, inner, clock, target_ns, op_id="a"):
        self._inner = inner
        self._clock = clock
        self._target_ns = target_ns
        self._op_id = op_id

    def route(self, operation, state):
        decision = self._inner.route(operation, state)
        if operation.op_id == self._op_id:
            self._clock.advance(
                self._target_ns - self._clock.monotonic_ns()
            )
        return decision


class AdvancingVerifier:
    def __init__(self, inner, clock, target_ns, op_id="a"):
        self._inner = inner
        self._clock = clock
        self._target_ns = target_ns
        self._op_id = op_id

    def verify(self, operation, candidate, state):
        verdict = self._inner.verify(operation, candidate, state)
        if operation.op_id == self._op_id:
            self._clock.advance(
                self._target_ns - self._clock.monotonic_ns()
            )
        return verdict


def advance_clock_to(clock, target_ns):
    remaining = target_ns - clock.monotonic_ns()
    if remaining > 0:
        clock.advance(remaining)


def advancing_resolve(clock, target_ns, op_id):
    """Обёртка resolve_inputs: на op_id двигает часы к target_ns."""

    def wrapper(plan, current_op_id, outcomes):
        if current_op_id == op_id:
            advance_clock_to(clock, target_ns)
        return resolve_inputs(plan, current_op_id, outcomes)

    return wrapper


def advancing_fsync_patch(
    task_dir: Path, state_path: Path, clock, target_ns, skip=0
):
    """Инъекция в fsync временного файла замены снимка.

    На (skip+1)-м fsync временного файла замены снимка двигает внедрённые
    часы к target_ns (граница >= проверяется guard'ом после fsync).
    Возвращает patcher, состояние счётчика и снимки state.json до замены.
    """
    real_fsync = os.fsync
    fired = {"replacements": 0, "fired": 0}
    pre_texts = []

    def side_effect(fd):
        is_replace_tmp = (
            state_path.exists()
            and any(
                path.name.endswith(".tmp") for path in task_dir.iterdir()
            )
        )
        if is_replace_tmp:
            if fired["replacements"] == skip and fired["fired"] == 0:
                pre_texts.append(state_path.read_text(encoding="utf-8"))
                advance_clock_to(clock, target_ns)
                fired["fired"] += 1
            fired["replacements"] += 1
        return real_fsync(fd)

    patcher = mock.patch(
        "harness.state.os.fsync", side_effect=side_effect
    )
    return patcher, fired, pre_texts


def failing_tmp_fsync_patch(task_dir: Path, fail_on=0):
    """Инъекция ENOSPC в N-й fsync временного файла замены снимка.

    Считаются только fsync, выполняемые при существующем `.tmp`-файле в
    каталоге задачи (fsync lock/журнала проходят штатно). Перед отказом
    сохраняется текст снимка для сверки неизменности.
    """
    real_fsync = os.fsync
    state = {"seen": 0, "pre_text": None}

    def side_effect(fd):
        has_tmp = task_dir.exists() and any(
            path.name.endswith(".tmp") for path in task_dir.iterdir()
        )
        if has_tmp:
            if state["seen"] == fail_on:
                state["pre_text"] = (
                    task_dir / "state.json"
                ).read_text(encoding="utf-8")
                raise OSError(errno.ENOSPC, "no space")
            state["seen"] += 1
        return real_fsync(fd)

    patcher = mock.patch(
        "harness.state.os.fsync", side_effect=side_effect
    )
    return patcher, state


class ExpiringRouter:
    """Продвигает часы к границе и бросает RouteError (истёк бюджет)."""

    def __init__(self, inner, clock, target_ns, op_id="a"):
        self._inner = inner
        self._clock = clock
        self._target_ns = target_ns
        self._op_id = op_id

    def route(self, operation, state):
        if operation.op_id == self._op_id:
            advance_clock_to(self._clock, self._target_ns)
            raise RouteError("unavailable", operation.op_id)
        return self._inner.route(operation, state)


class BadDecisionRouter:
    """Router, возвращающий не RouteDecision."""

    def route(self, operation, state):
        return object()


class AdvancingBadVerifier:
    """Верификатор: на op_id продвигает часы и падает/возвращает мусор."""

    def __init__(self, inner, clock, target_ns, mode, op_id="a"):
        self._inner = inner
        self._clock = clock
        self._target_ns = target_ns
        self._mode = mode
        self._op_id = op_id

    def verify(self, operation, candidate, state):
        if operation.op_id == self._op_id:
            advance_clock_to(self._clock, self._target_ns)
            if self._mode == "exception":
                raise RuntimeError("verifier boom")
            return object()
        return self._inner.verify(operation, candidate, state)


class _SinkAppendThenFailLease(TaskLease):
    """Lease: sink делает реальный append и затем падает RuntimeError."""

    def record_attempt(self, record):
        self._store.sink_calls += 1
        super().record_attempt(record)
        raise RuntimeError("sink failed after append")


class SinkAppendThenFailStore(StateStore):
    def __init__(self, root):
        super().__init__(root)
        self.sink_calls = 0

    def _make_lease(self, scope, task_id, token, lock_path):
        return _SinkAppendThenFailLease(
            self, scope, task_id, token, lock_path
        )


class _AdvancingSerializerLease(TaskLease):
    """Lease: сериализатор двигает часы к target до вызова guard."""

    def __init__(
        self, store, scope, task_id, token, lock_path, clock, target_ns
    ):
        super().__init__(store, scope, task_id, token, lock_path)
        self._clock = clock
        self._target_ns = target_ns
        self.pre_texts = []

    def _serialize_state(self, state):
        state_path = self.lock_path.parent / "state.json"
        self.pre_texts.append(state_path.read_text(encoding="utf-8"))
        text = super()._serialize_state(state)
        advance_clock_to(self._clock, self._target_ns)
        return text


class AdvancingSerializerStore(StateStore):
    def __init__(self, root, clock, target_ns):
        super().__init__(root)
        self.clock = clock
        self.target_ns = target_ns
        self.leases = []

    def _make_lease(self, scope, task_id, token, lock_path):
        lease = _AdvancingSerializerLease(
            self,
            scope,
            task_id,
            token,
            lock_path,
            self.clock,
            self.target_ns,
        )
        self.leases.append(lease)
        return lease


class HandoffStore(StateStore):
    """Перед захватом lease выполняет сторонний commit чужого владельца."""

    def __init__(self, root):
        super().__init__(root)
        self.handed_off = False

    def lease(self, scope, task_id):
        if not self.handed_off:
            self.handed_off = True
            other = StateStore(self.root)
            with other.lease(scope, task_id) as foreign:
                foreign.commit(
                    1, StateChanges(calls_used=1)
                )
        return super().lease(scope, task_id)


class JournalHandoffStore(StateStore):
    """Перед захватом lease сторонний владелец пишет попытку в журнал."""

    def __init__(self, root):
        super().__init__(root)
        self.handed_off = False
        self.foreign_record = None

    def lease(self, scope, task_id):
        if not self.handed_off:
            self.handed_off = True
            record = AttemptRecord(
                run_id=scope.run_id,
                variant=scope.variant,
                block_id=scope.block_id,
                task_id=task_id,
                op_id="a",
                attempt=1,
                status="accepted",
                started_ns=0,
                finished_ns=0,
                calls=1,
                route_id="static-w",
                executor_ref="code",
                backend_ref=None,
                route_reason="static_w_code",
                device=None,
                executor_version="foreign-1",
                error=None,
            )
            other = StateStore(self.root)
            with other.lease(scope, task_id) as foreign:
                foreign.record_attempt(record)
            self.foreign_record = record
        return super().lease(scope, task_id)


class CorruptJournalStore(StateStore):
    """Перед захватом lease пишет битую строку в журнал попыток."""

    def __init__(self, root):
        super().__init__(root)
        self.corrupted = False

    def lease(self, scope, task_id):
        if not self.corrupted:
            self.corrupted = True
            journal = self._journal_path(scope, task_id)
            journal.write_text("{bad\n", encoding="utf-8")
        return super().lease(scope, task_id)


class RuntimeTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.store = StateStore(self.root)
        self.scope = ExecutionScope("run-1", "W", "block-1")

    def tearDown(self):
        self._tmp.cleanup()

    def make_runtime(
        self,
        executors,
        verifiers,
        clock,
        router=None,
        scope=None,
    ):
        if router is None:
            router = StaticRouter(
                {"code", "tool", "llm"}, {"primary"}
            )
        return Runtime(
            self.store,
            scope if scope is not None else self.scope,
            router,
            executors,
            verifiers,
            clock=clock,
        )

    def build_mvp_executors(
        self, check_value=True, find_path="docs/b.md"
    ):
        extraction = {
            "instruction": "Подготовить отчёт по проекту",
            "deadline": None,
        }

        def llm_responder(operation, prepared, env):
            if operation.op_id == "find_file":
                return completed(
                    {
                        "path": find_path,
                        "reason": "в документе есть поручение",
                    },
                    version="find-stub-1",
                )
            if operation.op_id == "extract_instruction":
                return completed(extraction, version="extract-stub-1")
            raise AssertionError("unexpected llm operation")

        def code_responder(operation, prepared, env):
            if operation.op_id == "check_structure":
                return completed(check_value, version="check-stub-1")
            if operation.op_id == "independent":
                return completed(True, version="independent-stub-1")
            raise AssertionError("unexpected code operation")

        llm = RecordingExecutor(llm_responder)
        code = RecordingExecutor(code_responder)
        verifiers = {
            "public.file_in_manifest": FileInManifestVerifier(),
            "public.json_schema": JsonSchemaVerifier(),
            "public.structure": StructureVerifier(),
        }
        return (
            {"llm": llm, "code": code},
            verifiers,
            llm,
            code,
            extraction,
        )


class EndToEndTests(RuntimeTestCase):
    def test_mvp_flow_end_to_end(self):
        clock = ManualClock()
        task = build_mvp_task()
        executors, verifiers, llm, code, extraction = (
            self.build_mvp_executors(check_value=True)
        )
        runtime = self.make_runtime(executors, verifiers, clock)
        result = runtime.run(task)

        self.assertIsInstance(result, TaskResult)
        self.assertEqual(result.task_id, "kb-instruction-001")
        self.assertEqual(result.status, "ready")
        self.assertEqual(
            result.source, OutputRef("extract_instruction", "")
        )
        # create → ревизия 1; первая публикация → 2, вторая → 3, третья → 4.
        self.assertEqual(result.revision, 3)
        self.assertEqual(result.value, extraction)
        self.assertIsNone(result.error)

        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(len(code.calls), 1)
        extract_call = [
            call
            for call in llm.calls
            if call["operation"].op_id == "extract_instruction"
        ][0]
        prepared = extract_call["prepared"]
        self.assertEqual(prepared.resolved.values["file"], "docs/b.md")
        self.assertEqual(
            prepared.resolved.values["fields"],
            ("instruction", "deadline"),
        )
        self.assertEqual(
            prepared.resolved.provenance["/file"],
            Origin(OutputRef("find_file", "/path"), 2),
        )
        check_prepared = code.calls[0]["prepared"]
        self.assertEqual(
            check_prepared.resolved.values["candidate"], extraction
        )
        self.assertEqual(
            check_prepared.resolved.provenance["/candidate"],
            Origin(OutputRef("extract_instruction", ""), 3),
        )

        # ExecutionEnv.deadline_ns — абсолютный deadline на шкале часов.
        self.assertEqual(
            llm.calls[0]["env"].workspace_ref,
            "public-snapshot:kb-2026-12",
        )
        self.assertEqual(llm.calls[0]["env"].deadline_ns, 60_000_000_000)
        self.assertEqual(
            extract_call["env"].deadline_ns, 60_000_000_000
        )
        self.assertEqual(
            code.calls[0]["env"].deadline_ns, 5_000_000_000
        )

        loaded = self.store.load(self.scope, "kb-instruction-001")
        self.assertEqual(loaded.status, "finished")
        self.assertEqual(loaded.result, result)
        self.assertEqual(loaded.calls_used, 3)
        self.assertEqual(loaded.revision, 5)
        for op_id, expected_revision in (
            ("find_file", 2),
            ("extract_instruction", 3),
            ("check_structure", 4),
        ):
            outcome = loaded.ops[op_id]
            self.assertEqual(outcome.status, "accepted")
            self.assertEqual(
                outcome.output.revision, expected_revision
            )
            self.assertEqual(outcome.output.task_id, "kb-instruction-001")
            self.assertEqual(outcome.output.op_id, op_id)

        attempts = self.store.attempts(self.scope, "kb-instruction-001")
        self.assertEqual(len(attempts), 3)
        self.assertEqual(
            [record.op_id for record in attempts],
            ["find_file", "extract_instruction", "check_structure"],
        )
        self.assertTrue(all(record.attempt == 1 for record in attempts))
        self.assertTrue(
            all(record.status == "accepted" for record in attempts)
        )
        self.assertTrue(all(record.calls == 1 for record in attempts))
        self.assertTrue(all(record.device is None for record in attempts))
        self.assertTrue(
            all(
                record.run_id == "run-1"
                and record.variant == "W"
                and record.block_id == "block-1"
                and record.task_id == "kb-instruction-001"
                for record in attempts
            )
        )
        self.assertEqual(
            [record.route_id for record in attempts],
            ["static-w", "static-w", "static-w"],
        )
        self.assertEqual(
            [record.executor_ref for record in attempts],
            ["llm", "llm", "code"],
        )
        self.assertEqual(
            [record.backend_ref for record in attempts],
            ["primary", "primary", None],
        )
        self.assertEqual(
            [record.route_reason for record in attempts],
            ["static_w_llm", "static_w_llm", "static_w_code"],
        )
        self.assertEqual(
            [record.executor_version for record in attempts],
            ["find-stub-1", "extract-stub-1", "check-stub-1"],
        )
        journal = (
            self.store._task_dir(self.scope, "kb-instruction-001")
            / "attempts.jsonl"
        )
        for line in journal.read_text(encoding="utf-8").splitlines():
            data = json.loads(line)
            self.assertIn("duration_ns", data)
            self.assertIn("route_reason", data)
            self.assertEqual(
                data["duration_ns"],
                data["finished_ns"] - data["started_ns"],
            )
        self.assertTrue(
            all(
                record.started_ns == 0 and record.finished_ns == 0
                for record in attempts
            )
        )
        self.assertTrue(all(record.error is None for record in attempts))

    def test_rejected_find_file_blocks_dependents_and_independent_continues(
        self,
    ):
        clock = ManualClock()
        data = json.loads(MVP_TASK_JSON)
        data["task_id"] = "kb-instruction-blocked"
        data["operations"].append(
            {
                "op_id": "independent",
                "kind": "verify",
                "execution": "code",
                "inputs": {},
                "input_types": {},
                "depends_on": [],
                "verifier_id": "public.structure",
                "effect": "pure",
                "cacheable": False,
                "limits": {
                    "deadline_ns": 5000000000,
                    "max_calls": 1,
                },
            }
        )
        task = task_from_json(json.dumps(data, ensure_ascii=False))
        executors, verifiers, llm, code, _ = self.build_mvp_executors(
            check_value=True, find_path="docs/z.md"
        )
        runtime = self.make_runtime(executors, verifiers, clock)
        result = runtime.run(task)

        self.assertEqual(
            [call["operation"].op_id for call in llm.calls],
            ["find_file"],
        )
        self.assertEqual(
            [call["operation"].op_id for call in code.calls],
            ["independent"],
        )
        loaded = self.store.load(
            self.scope, "kb-instruction-blocked"
        )
        self.assertEqual(loaded.ops["find_file"].status, "rejected")
        self.assertEqual(
            loaded.ops["extract_instruction"].status, "blocked"
        )
        self.assertEqual(
            loaded.ops["check_structure"].status, "blocked"
        )
        self.assertEqual(
            loaded.ops["independent"].status, "accepted"
        )
        self.assertEqual(result.status, "blocked")
        self.assertEqual(result.error, "source_blocked")
        self.assertEqual(
            result.source, OutputRef("extract_instruction", "")
        )
        self.assertIsNone(result.revision)
        self.assertIsNone(result.value)
        self.assertEqual(
            loaded.op_errors["extract_instruction"], "source_rejected"
        )
        self.assertEqual(
            loaded.op_errors["check_structure"], "source_blocked"
        )
        self.assertNotIn("find_file", loaded.op_errors)
        self.assertNotIn("independent", loaded.op_errors)

        attempts = self.store.attempts(
            self.scope, "kb-instruction-blocked"
        )
        self.assertEqual(
            [
                (record.op_id, record.status, record.calls, record.error)
                for record in attempts
            ],
            [
                ("find_file", "rejected", 1, None),
                ("extract_instruction", "blocked", 0, "source_rejected"),
                ("check_structure", "blocked", 0, "source_blocked"),
                ("independent", "accepted", 1, None),
            ],
        )
        self.assertTrue(all(record.attempt == 1 for record in attempts))
        # find_file дошёл до маршрута и верификатора — поля маршрута есть.
        self.assertEqual(attempts[0].route_id, "static-w")
        self.assertEqual(attempts[0].executor_ref, "llm")
        self.assertEqual(attempts[0].backend_ref, "primary")
        self.assertEqual(attempts[0].executor_version, "find-stub-1")
        # blocked-операции до маршрута: маршрут None.
        for record in attempts[1:3]:
            self.assertIsNone(record.route_id)
            self.assertIsNone(record.executor_ref)
            self.assertIsNone(record.backend_ref)
        self.assertEqual(attempts[3].route_id, "static-w")
        self.assertEqual(attempts[3].executor_ref, "code")
        self.assertIsNone(attempts[3].backend_ref)

    def test_rejected_check_structure_keeps_ready_but_external_fails(
        self,
    ):
        clock = ManualClock()
        task = build_mvp_task()
        executors, verifiers, _, _, extraction = (
            self.build_mvp_executors(check_value=False)
        )
        runtime = self.make_runtime(executors, verifiers, clock)
        result = runtime.run(task)
        loaded = self.store.load(self.scope, task.task_id)

        self.assertEqual(loaded.ops["find_file"].status, "accepted")
        self.assertEqual(
            loaded.ops["extract_instruction"].status, "accepted"
        )
        self.assertEqual(
            loaded.ops["check_structure"].status, "rejected"
        )
        # TaskResult.ready — кандидат для внешнего checker, не ok.
        self.assertEqual(result.status, "ready")
        self.assertEqual(result.value, extraction)
        self.assertEqual(result.revision, 3)
        self.assertIsNone(result.error)

        checker = MandatoryBranchChecker(("check_structure",))
        self.assertFalse(checker.check(result, loaded))
        self.assertIs(checker.ok, False)
        self.assertEqual(checker.received, extraction)

        # Положительный контроль: все ветви accepted → внешний ok.
        positive_scope = ExecutionScope("run-1", "W", "block-2")
        executors2, verifiers2, _, _, extraction2 = (
            self.build_mvp_executors(check_value=True)
        )
        runtime2 = self.make_runtime(
            executors2,
            verifiers2,
            ManualClock(),
            scope=positive_scope,
        )
        result2 = runtime2.run(task)
        loaded2 = self.store.load(positive_scope, task.task_id)
        checker2 = MandatoryBranchChecker(("check_structure",))
        self.assertTrue(checker2.check(result2, loaded2))
        self.assertEqual(result2.status, "ready")
        self.assertEqual(result2.value, extraction2)


class BudgetTests(RuntimeTestCase):
    def test_budget_deadline_stops_after_executor_advances_clock(self):
        # 1500 — за task_deadline; 1000 — граница now == deadline (>=).
        for advance_ns in (1500, 1000):
            with self.subTest(advance_ns=advance_ns):
                clock = ManualClock()
                scope = ExecutionScope(
                    "run-1", "W", "budget-" + str(advance_ns)
                )

                def responder(operation, prepared, env):
                    if operation.op_id == "a":
                        clock.advance(advance_ns)
                        return completed("a-value", version="a-stub-1")
                    return completed("b-value", version="b-stub-1")

                executor = RecordingExecutor(responder)
                verifier = RecordingVerifier(True)
                a = make_operation(
                    "a",
                    execution="code",
                    verifier_id="v.accept",
                    limits=Limits(1000, 1),
                )
                b = make_operation(
                    "b",
                    execution="code",
                    verifier_id="v.accept",
                    depends_on=("a",),
                    limits=Limits(1000, 1),
                )
                c = make_operation(
                    "c",
                    execution="code",
                    verifier_id="v.accept",
                    limits=Limits(1000, 1),
                )
                task = make_task(
                    [a, b, c],
                    result_ref=OutputRef("c", ""),
                    limits=Limits(1000, 5),
                    task_id="budget-task",
                )
                runtime = self.make_runtime(
                    {"code": executor},
                    {"v.accept": verifier},
                    clock,
                    scope=scope,
                )
                result = runtime.run(task)
                loaded = self.store.load(scope, "budget-task")

                self.assertEqual(loaded.ops["a"].status, "failed")
                self.assertEqual(loaded.ops["b"].status, "blocked")
                self.assertEqual(loaded.ops["c"].status, "skipped")
                self.assertEqual(result.status, "skipped")
                self.assertEqual(result.error, "source_skipped")
                self.assertIsNone(result.revision)
                self.assertIsNone(result.value)
                self.assertEqual(loaded.status, "finished")
                self.assertEqual(loaded.result, result)
                self.assertEqual(verifier.calls, [])
                self.assertEqual(
                    [call["operation"].op_id for call in executor.calls],
                    ["a"],
                )
                attempts = self.store.attempts(scope, "budget-task")
                self.assertEqual(len(attempts), 1)
                self.assertEqual(attempts[0].op_id, "a")
                self.assertEqual(attempts[0].status, "failed")
                self.assertEqual(
                    attempts[0].error, "deadline_exceeded"
                )
                self.assertEqual(attempts[0].calls, 1)
                # Единственный итог: повторный run отклоняется.
                with self.assertRaises(StateError) as ctx:
                    runtime.run(task)
                self.assertEqual(ctx.exception.code, "task_exists")

    def test_max_calls_stops_second_independent_operation(self):
        clock = ManualClock()
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        b = make_operation(
            "b", execution="code", verifier_id="v.accept"
        )
        task = make_task(
            [a, b],
            result_ref=OutputRef("a", ""),
            limits=Limits(1_000_000, 1),
        )
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed(
                operation.op_id + "-value",
                version=operation.op_id + "-stub-1",
            )
        )
        verifier = RecordingVerifier(True)
        runtime = self.make_runtime(
            {"code": executor}, {"v.accept": verifier}, clock
        )
        result = runtime.run(task)
        loaded = self.store.load(self.scope, "task-1")

        self.assertEqual(loaded.ops["a"].status, "accepted")
        self.assertEqual(loaded.ops["b"].status, "skipped")
        self.assertEqual(loaded.calls_used, 1)
        self.assertEqual(result.status, "ready")
        self.assertEqual(result.source, OutputRef("a", ""))
        self.assertEqual(result.revision, 2)
        self.assertEqual(result.value, "a-value")
        self.assertEqual(
            [call["operation"].op_id for call in verifier.calls],
            ["a"],
        )
        attempts = self.store.attempts(self.scope, "task-1")
        self.assertEqual(
            [(record.op_id, record.status) for record in attempts],
            [("a", "accepted")],
        )

    def test_op_deadline_fails_operation_and_independent_continues(
        self,
    ):
        clock = ManualClock()

        def responder(operation, prepared, env):
            if operation.op_id == "a":
                clock.advance(600)
                return completed("a-value", version="a-stub-1")
            return completed("b-value", version="b-stub-1")

        executor = RecordingExecutor(responder)
        verifier = RecordingVerifier(True)
        a = make_operation(
            "a",
            execution="code",
            verifier_id="v.accept",
            limits=Limits(500, 1),
        )
        b = make_operation(
            "b",
            execution="code",
            verifier_id="v.accept",
            limits=Limits(1000, 1),
        )
        task = make_task(
            [a, b],
            result_ref=OutputRef("b", ""),
            limits=Limits(10_000, 5),
        )
        runtime = self.make_runtime(
            {"code": executor}, {"v.accept": verifier}, clock
        )
        result = runtime.run(task)

        self.assertEqual(
            [call["operation"].op_id for call in executor.calls],
            ["a", "b"],
        )
        self.assertEqual(executor.calls[0]["env"].deadline_ns, 500)
        self.assertEqual(executor.calls[1]["env"].deadline_ns, 1600)
        # Кандидат a не верифицируется; верифицируется только b.
        self.assertEqual(
            [call["operation"].op_id for call in verifier.calls],
            ["b"],
        )
        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.ops["a"].status, "failed")
        self.assertEqual(loaded.ops["b"].status, "accepted")
        self.assertEqual(result.status, "ready")
        self.assertEqual(result.value, "b-value")
        self.assertEqual(result.revision, 3)
        attempts = self.store.attempts(self.scope, "task-1")
        self.assertEqual(
            [
                (
                    record.op_id,
                    record.status,
                    record.calls,
                    record.error,
                    record.executor_version,
                )
                for record in attempts
            ],
            [
                ("a", "failed", 1, "deadline_exceeded", "a-stub-1"),
                ("b", "accepted", 1, None, "b-stub-1"),
            ],
        )
        self.assertEqual(attempts[0].started_ns, 0)
        self.assertEqual(attempts[0].finished_ns, 600)
        self.assertEqual(attempts[1].started_ns, 600)
        self.assertEqual(attempts[1].finished_ns, 600)


    def test_router_advancing_to_op_deadline_fails_operation(self):
        clock = ManualClock()
        a = make_operation(
            "a",
            execution="code",
            verifier_id="v.accept",
            limits=Limits(500, 1),
        )
        b = make_operation(
            "b",
            execution="code",
            verifier_id="v.accept",
            limits=Limits(1000, 1),
        )
        task = make_task(
            [a, b],
            result_ref=OutputRef("b", ""),
            limits=Limits(10_000, 5),
        )
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed(
                operation.op_id + "-value",
                version=operation.op_id + "-stub-1",
            )
        )
        verifier = RecordingVerifier(True)
        router = AdvancingRouter(
            StaticRouter({"code", "tool", "llm"}, {"primary"}),
            clock,
            500,
            op_id="a",
        )
        runtime = self.make_runtime(
            {"code": executor},
            {"v.accept": verifier},
            clock,
            router=router,
        )
        result = runtime.run(task)

        self.assertEqual(
            [call["operation"].op_id for call in executor.calls], ["b"]
        )
        self.assertEqual(
            [call["operation"].op_id for call in verifier.calls], ["b"]
        )
        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.ops["a"].status, "failed")
        self.assertEqual(loaded.ops["b"].status, "accepted")
        self.assertEqual(loaded.op_errors["a"], "deadline_exceeded")
        self.assertNotIn("b", loaded.op_errors)
        self.assertEqual(result.status, "ready")
        self.assertEqual(result.value, "b-value")
        attempts = self.store.attempts(self.scope, "task-1")
        self.assertEqual(
            [
                (
                    record.op_id,
                    record.status,
                    record.calls,
                    record.error,
                    record.executor_version,
                )
                for record in attempts
            ],
            [
                ("a", "failed", 0, "deadline_exceeded", None),
                ("b", "accepted", 1, None, "b-stub-1"),
            ],
        )
        self.assertEqual(attempts[0].route_id, "static-w")
        self.assertEqual(attempts[0].executor_ref, "code")
        self.assertIsNone(attempts[0].backend_ref)
        self.assertEqual(attempts[0].route_reason, "static_w_code")
        self.assertEqual(attempts[0].started_ns, 0)
        self.assertEqual(attempts[0].finished_ns, 500)

    def test_verifier_advancing_to_op_deadline_blocks_publication(self):
        clock = ManualClock()
        a = make_operation(
            "a",
            execution="code",
            verifier_id="v.accept",
            limits=Limits(500, 1),
        )
        b = make_operation(
            "b",
            execution="code",
            verifier_id="v.accept",
            limits=Limits(1000, 1),
        )
        task = make_task(
            [a, b],
            result_ref=OutputRef("b", ""),
            limits=Limits(10_000, 5),
        )
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed(
                operation.op_id + "-value",
                version=operation.op_id + "-stub-1",
            )
        )
        verifier = AdvancingVerifier(
            RecordingVerifier(True), clock, 500, op_id="a"
        )
        runtime = self.make_runtime(
            {"code": executor},
            {"v.accept": verifier},
            clock,
        )
        result = runtime.run(task)

        self.assertEqual(
            [call["operation"].op_id for call in executor.calls],
            ["a", "b"],
        )
        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.ops["a"].status, "failed")
        self.assertIsNone(loaded.ops["a"].output)
        self.assertEqual(loaded.ops["b"].status, "accepted")
        self.assertEqual(loaded.op_errors["a"], "deadline_exceeded")
        self.assertNotIn("b", loaded.op_errors)
        self.assertEqual(result.status, "ready")
        self.assertEqual(result.value, "b-value")
        attempts = self.store.attempts(self.scope, "task-1")
        self.assertEqual(
            [
                (
                    record.op_id,
                    record.status,
                    record.calls,
                    record.error,
                    record.executor_version,
                )
                for record in attempts
            ],
            [
                ("a", "failed", 1, "deadline_exceeded", "a-stub-1"),
                ("b", "accepted", 1, None, "b-stub-1"),
            ],
        )
        self.assertEqual(attempts[0].route_id, "static-w")
        self.assertEqual(attempts[0].finished_ns, 500)
        self.assertEqual(attempts[1].started_ns, 500)

    def test_terminalization_with_staged_statuses_chain(self):
        clock = ManualClock()
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        b = make_operation(
            "b",
            execution="code",
            verifier_id="v.accept",
            depends_on=("a",),
        )
        c = make_operation(
            "c",
            execution="code",
            verifier_id="v.accept",
            depends_on=("b",),
        )
        task = make_task(
            [a, b, c],
            result_ref=OutputRef("c", ""),
            limits=Limits(10_000_000, 1),
        )
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed(
                "a-value", version="a-stub-1"
            )
        )
        verifier = RecordingVerifier(True)
        runtime = self.make_runtime(
            {"code": executor}, {"v.accept": verifier}, clock
        )
        result = runtime.run(task)

        self.assertEqual(
            [call["operation"].op_id for call in executor.calls], ["a"]
        )
        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.ops["a"].status, "accepted")
        self.assertEqual(loaded.ops["b"].status, "skipped")
        self.assertEqual(loaded.ops["c"].status, "blocked")
        self.assertEqual(
            loaded.op_errors["c"], "dependency_not_accepted"
        )
        self.assertNotIn("b", loaded.op_errors)
        self.assertNotIn("a", loaded.op_errors)
        self.assertEqual(result.status, "blocked")
        self.assertEqual(result.error, "source_blocked")
        self.assertEqual(result.source, OutputRef("c", ""))
        self.assertIsNone(result.revision)
        self.assertIsNone(result.value)
        attempts = self.store.attempts(self.scope, "task-1")
        self.assertEqual(
            [(record.op_id, record.status) for record in attempts],
            [("a", "accepted")],
        )


class FailurePathTests(RuntimeTestCase):
    def test_input_errors_fail_without_executor_and_block_dependents(
        self,
    ):
        clock = ManualClock()

        def responder(operation, prepared, env):
            if operation.op_id == "a":
                return completed({"x": 1}, version="a-stub-1")
            return completed(
                operation.op_id + "-value",
                version=operation.op_id + "-stub-1",
            )

        executor = RecordingExecutor(responder)
        verifier = RecordingVerifier(True)
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        b = make_operation(
            "b",
            execution="code",
            verifier_id="v.accept",
            depends_on=("a",),
            inputs={"v": {"$ref": {"op_id": "a", "pointer": "/missing"}}},
            input_types={"v": "string"},
        )
        c = make_operation(
            "c",
            execution="code",
            verifier_id="v.accept",
            depends_on=("b",),
        )
        e = make_operation(
            "e",
            execution="code",
            verifier_id="v.accept",
            depends_on=("a",),
            inputs={"v": {"$ref": {"op_id": "a", "pointer": "/x"}}},
            input_types={"v": "string"},
        )
        f = make_operation(
            "f",
            execution="code",
            verifier_id="v.accept",
            depends_on=("e",),
        )
        d = make_operation(
            "d", execution="code", verifier_id="v.accept"
        )
        task = make_task(
            [a, b, c, e, f, d],
            result_ref=OutputRef("d", ""),
            limits=Limits(100_000, 10),
        )
        runtime = self.make_runtime(
            {"code": executor}, {"v.accept": verifier}, clock
        )
        result = runtime.run(task)

        self.assertEqual(
            [call["operation"].op_id for call in executor.calls],
            ["a", "d"],
        )
        self.assertEqual(
            [call["operation"].op_id for call in verifier.calls],
            ["a", "d"],
        )
        loaded = self.store.load(self.scope, "task-1")
        statuses = {
            op_id: outcome.status
            for op_id, outcome in loaded.ops.items()
        }
        self.assertEqual(
            statuses,
            {
                "a": "accepted",
                "b": "failed",
                "c": "blocked",
                "e": "failed",
                "f": "blocked",
                "d": "accepted",
            },
        )
        self.assertEqual(
            dict(loaded.op_errors),
            {
                "b": "missing_path",
                "c": "source_failed",
                "e": "type_mismatch",
                "f": "source_failed",
            },
        )
        self.assertEqual(result.status, "ready")
        self.assertEqual(result.value, "d-value")
        self.assertEqual(result.revision, 7)
        self.assertEqual(
            result.revision, loaded.ops["d"].output.revision
        )

        attempts = self.store.attempts(self.scope, "task-1")
        self.assertEqual(len(attempts), 6)
        by_op = {record.op_id: record for record in attempts}
        self.assertEqual(
            (
                by_op["b"].status,
                by_op["b"].calls,
                by_op["b"].error,
                by_op["b"].route_id,
            ),
            ("failed", 0, "missing_path", None),
        )
        self.assertEqual(
            (
                by_op["c"].status,
                by_op["c"].calls,
                by_op["c"].error,
            ),
            ("blocked", 0, "source_failed"),
        )
        self.assertEqual(
            (
                by_op["e"].status,
                by_op["e"].calls,
                by_op["e"].error,
            ),
            ("failed", 0, "type_mismatch"),
        )
        self.assertEqual(
            (
                by_op["f"].status,
                by_op["f"].calls,
                by_op["f"].error,
            ),
            ("blocked", 0, "source_failed"),
        )
        self.assertEqual(by_op["d"].status, "accepted")

    def test_fail_closed_on_source_pending_and_invalid_outcome(self):
        cases = (
            (
                "source_pending",
                lambda ops: ops.__setitem__(
                    "a", OpOutcome("pending")
                ),
            ),
            (
                "invalid_outcome",
                lambda ops: ops.__setitem__(
                    "ghost", OpOutcome("skipped")
                ),
            ),
        )
        for code, tamper in cases:
            with self.subTest(code=code):
                with tempfile.TemporaryDirectory() as tmp:
                    store = TamperingStore(Path(tmp))
                    store.tamper = tamper
                    scope = ExecutionScope(
                        "run-1", "W", "fail-" + code
                    )
                    a = make_operation(
                        "a", execution="code", verifier_id="v.accept"
                    )
                    b = make_operation(
                        "b",
                        execution="code",
                        verifier_id="v.accept",
                        depends_on=("a",),
                    )
                    task = make_task(
                        [a, b],
                        result_ref=OutputRef("b", ""),
                        task_id="fail-task",
                    )
                    clock = ManualClock()
                    executor = RecordingExecutor(
                        lambda operation, prepared, env: completed(
                            "a-value"
                        )
                    )
                    verifier = RecordingVerifier(True)
                    runtime = Runtime(
                        store,
                        scope,
                        StaticRouter(
                            {"code", "tool", "llm"}, {"primary"}
                        ),
                        {"code": executor},
                        {"v.accept": verifier},
                        clock=clock,
                    )
                    with self.assertRaises(ContractError) as ctx:
                        runtime.run(task)
                    self.assertEqual(ctx.exception.code, code)

                    loaded = store.load(scope, "fail-task")
                    self.assertEqual(loaded.status, "running")
                    self.assertIsNone(loaded.result)
                    self.assertEqual(loaded.revision, 2)
                    self.assertEqual(loaded.calls_used, 1)
                    self.assertEqual(
                        loaded.ops["a"].status, "accepted"
                    )
                    self.assertEqual(
                        loaded.ops["b"].status, "pending"
                    )
                    attempts = store.attempts(scope, "fail-task")
                    self.assertEqual(
                        [
                            (
                                record.op_id,
                                record.status,
                                record.calls,
                                record.error,
                            )
                            for record in attempts
                        ],
                        [
                            ("a", "accepted", 1, None),
                            ("b", "error", 0, code),
                        ],
                    )
                    self.assertEqual(attempts[1].attempt, 1)
                    self.assertIsNone(attempts[1].route_id)
                    self.assertIsNone(attempts[1].executor_ref)
                    self.assertIsNone(attempts[1].backend_ref)
                    self.assertEqual(
                        [
                            call["operation"].op_id
                            for call in executor.calls
                        ],
                        ["a"],
                    )

    def test_execution_mismatch_is_fail_closed(self):
        clock = ManualClock()
        a = make_operation(
            "a", execution="llm", verifier_id="v.accept"
        )
        task = make_task([a], result_ref=OutputRef("a", ""))
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed("a-value")
        )
        verifier = RecordingVerifier(True)
        runtime = self.make_runtime(
            {"llm": executor, "code": executor},
            {"v.accept": verifier},
            clock,
            router=WrongKindRouter(),
        )
        with self.assertRaises(ContractError) as ctx:
            runtime.run(task)
        self.assertEqual(ctx.exception.code, "execution_mismatch")

        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.status, "running")
        self.assertEqual(loaded.revision, 1)
        self.assertEqual(loaded.ops["a"].status, "pending")
        self.assertIsNone(loaded.result)
        self.assertEqual(executor.calls, [])
        self.assertEqual(verifier.calls, [])
        attempts = self.store.attempts(self.scope, "task-1")
        self.assertEqual(len(attempts), 1)
        record = attempts[0]
        self.assertEqual(
            (
                record.op_id,
                record.attempt,
                record.status,
                record.calls,
                record.error,
            ),
            ("a", 1, "error", 0, "execution_mismatch"),
        )
        self.assertEqual(record.route_id, "stub-policy")
        self.assertEqual(record.executor_ref, "code")
        self.assertIsNone(record.backend_ref)

    def test_unavailable_route_fails_operation_and_independent_continues(
        self,
    ):
        clock = ManualClock()
        a = make_operation(
            "a", execution="llm", verifier_id="v.accept"
        )
        b = make_operation(
            "b", execution="code", verifier_id="v.accept"
        )
        task = make_task([a, b], result_ref=OutputRef("b", ""))
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed(
                operation.op_id + "-value",
                version=operation.op_id + "-stub-1",
            )
        )
        verifier = RecordingVerifier(True)
        router = StaticRouter({"code"}, {"primary"})
        runtime = self.make_runtime(
            {"code": executor},
            {"v.accept": verifier},
            clock,
            router=router,
        )
        result = runtime.run(task)

        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.ops["a"].status, "failed")
        self.assertEqual(loaded.ops["b"].status, "accepted")
        self.assertEqual(loaded.op_errors["a"], "unavailable")
        self.assertNotIn("b", loaded.op_errors)
        self.assertEqual(
            self.store.load(self.scope, "task-1").op_errors["a"],
            "unavailable",
        )
        self.assertEqual(
            [call["operation"].op_id for call in executor.calls],
            ["b"],
        )
        self.assertEqual(result.status, "ready")
        self.assertEqual(result.value, "b-value")
        self.assertEqual(result.revision, 3)
        attempts = self.store.attempts(self.scope, "task-1")
        self.assertEqual(
            [
                (record.op_id, record.status, record.calls, record.error)
                for record in attempts
            ],
            [
                ("a", "failed", 0, "unavailable"),
                ("b", "accepted", 1, None),
            ],
        )
        self.assertIsNone(attempts[0].route_id)
        self.assertIsNone(attempts[0].executor_ref)
        self.assertIsNone(attempts[0].backend_ref)
        self.assertEqual(
            (
                attempts[1].route_id,
                attempts[1].executor_ref,
                attempts[1].backend_ref,
            ),
            ("static-w", "code", None),
        )

        # Отсутствие логической роли llm — тоже явный unavailable.
        scope2 = ExecutionScope("run-1", "W", "no-backend")
        executor2 = RecordingExecutor(
            lambda operation, prepared, env: completed(
                operation.op_id + "-value"
            )
        )
        verifier2 = RecordingVerifier(True)
        runtime2 = self.make_runtime(
            {"llm": executor2, "code": executor2},
            {"v.accept": verifier2},
            ManualClock(),
            router=StaticRouter({"llm", "code"}, set()),
            scope=scope2,
        )
        result2 = runtime2.run(task)
        loaded2 = self.store.load(scope2, "task-1")
        self.assertEqual(loaded2.ops["a"].status, "failed")
        self.assertEqual(loaded2.ops["b"].status, "accepted")
        self.assertEqual(result2.value, "b-value")

    def test_executor_exception_fails_operation_and_counts_call(self):
        clock = ManualClock()

        def responder(operation, prepared, env):
            if operation.op_id == "a":
                raise RuntimeError("boom")
            return completed("b-value", version="b-stub-1")

        executor = RecordingExecutor(responder)
        verifier = RecordingVerifier(True)
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        b = make_operation(
            "b", execution="code", verifier_id="v.accept"
        )
        task = make_task(
            [a, b],
            result_ref=OutputRef("b", ""),
            limits=Limits(10_000_000, 5),
        )
        runtime = self.make_runtime(
            {"code": executor}, {"v.accept": verifier}, clock
        )
        result = runtime.run(task)

        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.ops["a"].status, "failed")
        self.assertEqual(loaded.ops["b"].status, "accepted")
        self.assertEqual(loaded.calls_used, 2)
        self.assertEqual(result.status, "ready")
        self.assertEqual(result.value, "b-value")
        self.assertEqual(result.revision, 3)
        attempts = self.store.attempts(self.scope, "task-1")
        self.assertEqual(
            [
                (
                    record.op_id,
                    record.status,
                    record.calls,
                    record.error,
                    record.executor_version,
                )
                for record in attempts
            ],
            [
                ("a", "failed", 1, "executor_exception", "unknown"),
                ("b", "accepted", 1, None, "b-stub-1"),
            ],
        )
        self.assertEqual(attempts[0].executor_ref, "code")
        self.assertEqual(attempts[0].route_id, "static-w")

    def test_router_unexpected_exception_is_internal_error(self):
        clock = ManualClock()
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        task = make_task([a], result_ref=OutputRef("a", ""))
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed("a-value")
        )
        verifier = RecordingVerifier(True)
        runtime = self.make_runtime(
            {"code": executor},
            {"v.accept": verifier},
            clock,
            router=RaisingRouter(),
        )
        with self.assertRaises(ContractError) as ctx:
            runtime.run(task)
        self.assertEqual(ctx.exception.code, "internal_error")

        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.status, "running")
        self.assertEqual(loaded.revision, 1)
        self.assertEqual(loaded.ops["a"].status, "pending")
        self.assertIsNone(loaded.result)
        self.assertEqual(loaded.calls_used, 0)
        self.assertEqual(executor.calls, [])
        self.assertEqual(verifier.calls, [])
        attempts = self.store.attempts(self.scope, "task-1")
        self.assertEqual(len(attempts), 1)
        record = attempts[0]
        self.assertEqual(
            (
                record.op_id,
                record.attempt,
                record.status,
                record.calls,
                record.error,
            ),
            ("a", 1, "error", 0, "internal_error"),
        )
        self.assertIsNone(record.route_id)
        self.assertIsNone(record.executor_ref)
        self.assertIsNone(record.backend_ref)
        self.assertIsNone(record.route_reason)
        self.assertIsNone(record.executor_version)

    def test_journal_failure_after_commit_does_not_retry(self):
        clock = ManualClock()
        store = JournalFailAfterCommitStore(self.root)
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        task = make_task([a], result_ref=OutputRef("a", ""))
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed(
                "a-value", version="a-stub-1"
            )
        )
        verifier = RecordingVerifier(True)
        runtime = Runtime(
            store,
            self.scope,
            StaticRouter({"code", "tool", "llm"}, {"primary"}),
            {"code": executor},
            {"v.accept": verifier},
            clock=clock,
        )
        with self.assertRaises(StateError) as ctx:
            runtime.run(task)
        self.assertEqual(ctx.exception.code, "journal_write_failed")

        loaded = store.load(self.scope, "task-1")
        self.assertEqual(loaded.revision, 2)
        self.assertEqual(loaded.status, "running")
        self.assertIsNone(loaded.result)
        self.assertEqual(loaded.calls_used, 1)
        self.assertEqual(loaded.ops["a"].status, "accepted")
        self.assertEqual(loaded.ops["a"].output.revision, 2)
        self.assertEqual(len(executor.calls), 1)
        self.assertEqual(len(verifier.calls), 1)
        self.assertEqual(store.attempts(self.scope, "task-1"), ())

    def test_unknown_verifier_and_bad_candidates_fail_with_records(self):
        clock = ManualClock()

        def responder(operation, prepared, env):
            if operation.op_id == "a":
                return completed("a-value", version="a-stub-1")
            if operation.op_id == "b":
                return ExecutionResult(
                    status="timeout",
                    value=None,
                    executor_version="b-stub-1",
                )
            if operation.op_id == "c":
                return object()
            return completed("d-value", version="d-stub-1")

        executor = RecordingExecutor(responder)
        verifier = RecordingVerifier(True)
        a = make_operation(
            "a", execution="code", verifier_id="unknown.verifier"
        )
        b = make_operation(
            "b", execution="code", verifier_id="v.accept"
        )
        c = make_operation(
            "c", execution="code", verifier_id="v.accept"
        )
        d = make_operation(
            "d", execution="code", verifier_id="v.accept"
        )
        task = make_task(
            [a, b, c, d],
            result_ref=OutputRef("d", ""),
            limits=Limits(10_000_000, 5),
        )
        runtime = self.make_runtime(
            {"code": executor}, {"v.accept": verifier}, clock
        )
        result = runtime.run(task)
        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.ops["a"].status, "failed")
        self.assertEqual(loaded.ops["b"].status, "failed")
        self.assertEqual(loaded.ops["c"].status, "failed")
        self.assertEqual(loaded.ops["d"].status, "accepted")
        self.assertEqual(
            dict(loaded.op_errors),
            {
                "a": "unknown_verifier",
                "b": "executor_timeout",
                "c": "invalid_candidate",
            },
        )
        self.assertEqual(result.status, "ready")
        self.assertEqual(result.value, "d-value")
        self.assertEqual(
            [call["operation"].op_id for call in verifier.calls],
            ["d"],
        )
        attempts = self.store.attempts(self.scope, "task-1")
        self.assertEqual(
            [
                (
                    record.op_id,
                    record.status,
                    record.calls,
                    record.error,
                    record.executor_version,
                )
                for record in attempts
            ],
            [
                ("a", "failed", 0, "unknown_verifier", None),
                ("b", "failed", 1, "executor_timeout", "b-stub-1"),
                ("c", "failed", 1, "invalid_candidate", None),
                ("d", "accepted", 1, None, "d-stub-1"),
            ],
        )
        self.assertEqual(attempts[0].route_id, "static-w")
        self.assertEqual(attempts[0].executor_ref, "code")


class StateAndJournalTests(RuntimeTestCase):
    def test_repeated_read_and_task_exists(self):
        clock = ManualClock()
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        task = make_task([a], result_ref=OutputRef("a", ""))
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed(
                "a-value", version="a-stub-1"
            )
        )
        verifier = RecordingVerifier(True)
        runtime = self.make_runtime(
            {"code": executor}, {"v.accept": verifier}, clock
        )
        result = runtime.run(task)

        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.result, result)
        self.assertEqual(
            {op_id: o.status for op_id, o in loaded.ops.items()},
            {"a": "accepted"},
        )
        self.assertEqual(loaded.status, "finished")
        again = self.store.load(self.scope, "task-1")
        self.assertEqual(again, loaded)
        with self.assertRaises(StateError) as ctx:
            runtime.run(task)
        self.assertEqual(ctx.exception.code, "task_exists")
        self.assertEqual(self.store.load(self.scope, "task-1"), loaded)
        self.assertEqual(
            len(self.store.attempts(self.scope, "task-1")), 1
        )
        self.assertEqual(len(executor.calls), 1)

    def test_scope_isolation_same_task_id_in_two_blocks(self):
        task = make_task(
            [
                make_operation(
                    "a", execution="code", verifier_id="v.accept"
                )
            ],
            result_ref=OutputRef("a", ""),
        )
        scope1 = ExecutionScope("run-1", "W", "block-1")
        scope2 = ExecutionScope("run-1", "W", "block-2")

        def run_in_scope(value, scope):
            executor = RecordingExecutor(
                lambda operation, prepared, env: completed(
                    value, version="stub-1"
                )
            )
            runtime = self.make_runtime(
                {"code": executor},
                {"v.accept": RecordingVerifier(True)},
                ManualClock(),
                scope=scope,
            )
            return runtime.run(task)

        result1 = run_in_scope("value-b1", scope1)
        result2 = run_in_scope("value-b2", scope2)
        self.assertEqual(result1.value, "value-b1")
        self.assertEqual(result2.value, "value-b2")
        loaded1 = self.store.load(scope1, "task-1")
        loaded2 = self.store.load(scope2, "task-1")
        self.assertEqual(loaded1.result.value, "value-b1")
        self.assertEqual(loaded2.result.value, "value-b2")
        attempts1 = self.store.attempts(scope1, "task-1")
        attempts2 = self.store.attempts(scope2, "task-1")
        self.assertEqual(len(attempts1), 1)
        self.assertEqual(len(attempts2), 1)
        self.assertEqual(attempts1[0].block_id, "block-1")
        self.assertEqual(attempts2[0].block_id, "block-2")
        path1 = self.store._task_dir(scope1, "task-1") / "state.json"
        path2 = self.store._task_dir(scope2, "task-1") / "state.json"
        self.assertNotEqual(path1, path2)
        self.assertTrue(path1.exists())
        self.assertTrue(path2.exists())

    def test_journal_one_record_and_duplicate_rejected(self):
        clock = ManualClock()
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed(
                operation.op_id + "-value",
                version=operation.op_id + "-stub-1",
            )
        )
        verifier = RecordingVerifier(
            lambda operation, candidate, state: operation.op_id != "b"
        )
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        b = make_operation(
            "b", execution="code", verifier_id="v.accept"
        )
        c = make_operation(
            "c",
            execution="code",
            verifier_id="v.accept",
            depends_on=("b",),
        )
        task = make_task(
            [a, b, c],
            result_ref=OutputRef("c", ""),
            limits=Limits(10_000_000, 2),
        )
        runtime = self.make_runtime(
            {"code": executor}, {"v.accept": verifier}, clock
        )
        result = runtime.run(task)

        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.ops["a"].status, "accepted")
        self.assertEqual(loaded.ops["b"].status, "rejected")
        self.assertEqual(loaded.ops["c"].status, "blocked")
        self.assertEqual(result.status, "blocked")
        self.assertEqual(result.error, "source_blocked")
        attempts = self.store.attempts(self.scope, "task-1")
        self.assertEqual(
            [
                (record.op_id, record.attempt, record.status, record.calls)
                for record in attempts
            ],
            [
                ("a", 1, "accepted", 1),
                ("b", 1, "rejected", 1),
            ],
        )
        self.assertNotIn("c", [record.op_id for record in attempts])
        self.assertEqual(
            len({(r.op_id, r.attempt) for r in attempts}),
            len(attempts),
        )
        with self.assertRaises(StateError) as ctx:
            self.store.record_attempt(self.scope, attempts[0])
        self.assertEqual(ctx.exception.code, "duplicate_attempt")
        self.assertEqual(
            len(self.store.attempts(self.scope, "task-1")), 2
        )

    def test_serialization_failed_does_not_change_state(self):
        clock = ManualClock()
        store = SerializationFailingStore(self.root)
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        task = make_task([a], result_ref=OutputRef("a", ""))
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed(
                "a-value", version="a-stub-1"
            )
        )
        verifier = RecordingVerifier(True)
        runtime = Runtime(
            store,
            self.scope,
            StaticRouter({"code", "tool", "llm"}, {"primary"}),
            {"code": executor},
            {"v.accept": verifier},
            clock=clock,
        )
        with self.assertRaises(ContractError) as ctx:
            runtime.run(task)
        self.assertEqual(ctx.exception.code, "serialization_failed")

        loaded = store.load(self.scope, "task-1")
        self.assertEqual(loaded.revision, 1)
        self.assertEqual(loaded.status, "running")
        self.assertEqual(loaded.calls_used, 0)
        self.assertIsNone(loaded.result)
        self.assertEqual(loaded.ops["a"].status, "pending")
        self.assertIsNone(loaded.ops["a"].output)
        self.assertEqual(len(executor.calls), 1)
        attempts = store.attempts(self.scope, "task-1")
        self.assertEqual(len(attempts), 1)
        record = attempts[0]
        self.assertEqual(
            (
                record.op_id,
                record.attempt,
                record.status,
                record.calls,
                record.error,
                record.executor_version,
            ),
            ("a", 1, "error", 1, "serialization_failed", "a-stub-1"),
        )
        self.assertEqual(record.route_id, "static-w")
        self.assertEqual(record.executor_ref, "code")
        self.assertIsNone(record.backend_ref)
        self.assertEqual(record.route_reason, "static_w_code")

    def test_plan_error_and_execution_plan_rejected_before_state(self):
        clock = ManualClock()
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed("value")
        )
        verifier = RecordingVerifier(True)
        runtime = self.make_runtime(
            {"code": executor}, {"v.accept": verifier}, clock
        )
        bad = make_task(
            [
                make_operation(
                    "a", execution="code", verifier_id="v.accept"
                )
            ],
            result_ref=OutputRef("missing", ""),
        )
        with self.assertRaises(PlanError) as ctx:
            runtime.run(bad)
        self.assertEqual(ctx.exception.code, "unknown_result_source")
        with self.assertRaises(StateError) as ctx:
            self.store.load(self.scope, bad.task_id)
        self.assertEqual(ctx.exception.code, "unknown_task")

        good = make_task(
            [
                make_operation(
                    "a", execution="code", verifier_id="v.accept"
                )
            ],
            result_ref=OutputRef("a", ""),
        )
        with self.assertRaises(PlanError):
            runtime.run(ExecutionPlan(task=good))
        with self.assertRaises(StateError) as ctx:
            self.store.load(self.scope, good.task_id)
        self.assertEqual(ctx.exception.code, "unknown_task")
        self.assertEqual(executor.calls, [])

    def test_system_clock_and_default_clock_integration(self):
        clock = SystemClock()
        first = clock.monotonic_ns()
        second = clock.monotonic_ns()
        self.assertIsInstance(first, int)
        self.assertGreaterEqual(second, first)

        # Щедрые лимиты: реальные fsync/IO не должны исчерпывать бюджет.
        generous = Limits(60_000_000_000, 10)
        a = make_operation(
            "a",
            execution="code",
            verifier_id="v.accept",
            limits=generous,
        )
        task = make_task(
            [a], result_ref=OutputRef("a", ""), limits=generous
        )
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed("a-value")
        )
        verifier = RecordingVerifier(True)
        runtime = self.make_runtime(
            {"code": executor}, {"v.accept": verifier}, clock=None
        )
        result = runtime.run(task)
        self.assertEqual(result.status, "ready")
        attempts = self.store.attempts(self.scope, "task-1")
        self.assertEqual(len(attempts), 1)
        self.assertIsInstance(attempts[0].started_ns, int)
        self.assertGreaterEqual(attempts[0].started_ns, 0)
        self.assertLessEqual(
            attempts[0].started_ns, attempts[0].finished_ns
        )


class PreReplaceGuardTests(RuntimeTestCase):
    def test_serializer_advancing_clock_stops_acceptance_at_guard(self):
        # 500 — граница op_deadline (>= срабатывает), 499 — ещё можно.
        for target_ns, expected_status in ((500, "failed"), (499, "accepted")):
            with self.subTest(target_ns=target_ns):
                clock = ManualClock()
                store = AdvancingSerializerStore(
                    self.root, clock, target_ns
                )
                scope = ExecutionScope(
                    "run-1", "W", "guard-" + str(target_ns)
                )
                a = make_operation(
                    "a",
                    execution="code",
                    verifier_id="v.accept",
                    limits=Limits(500, 1),
                )
                b = make_operation(
                    "b",
                    execution="code",
                    verifier_id="v.accept",
                    limits=Limits(1000, 1),
                )
                task = make_task(
                    [a, b],
                    result_ref=OutputRef("b", ""),
                    limits=Limits(10_000, 5),
                    task_id="guard-task",
                )
                executor = RecordingExecutor(
                    lambda operation, prepared, env: completed(
                        operation.op_id + "-value",
                        version=operation.op_id + "-stub-1",
                    )
                )
                verifier = RecordingVerifier(True)
                runtime = Runtime(
                    store,
                    scope,
                    StaticRouter({"code", "tool", "llm"}, {"primary"}),
                    {"code": executor},
                    {"v.accept": verifier},
                    clock=clock,
                )
                result = runtime.run(task)
                loaded = store.load(scope, "guard-task")
                pre_texts = store.leases[0].pre_texts

                if expected_status == "failed":
                    # Снимок до commit принятия и до следующего commit не
                    # изменился: guard отменил os.replace.
                    self.assertEqual(pre_texts[0], pre_texts[1])
                    first = json.loads(pre_texts[0])
                    self.assertEqual(first["revision"], 1)
                    self.assertEqual(first["ops"]["a"]["status"], "pending")
                    second = json.loads(pre_texts[2])
                    self.assertEqual(second["revision"], 2)
                    self.assertEqual(second["ops"]["a"]["status"], "failed")
                    self.assertEqual(loaded.ops["a"].status, "failed")
                    self.assertIsNone(loaded.ops["a"].output)
                    self.assertEqual(
                        loaded.op_errors["a"], "deadline_exceeded"
                    )
                    self.assertNotIn("b", loaded.op_errors)
                    attempts = store.attempts(scope, "guard-task")
                    self.assertEqual(
                        [
                            (
                                record.op_id,
                                record.status,
                                record.calls,
                                record.error,
                                record.executor_version,
                            )
                            for record in attempts
                        ],
                        [
                            ("a", "failed", 1, "deadline_exceeded",
                             "a-stub-1"),
                            ("b", "accepted", 1, None, "b-stub-1"),
                        ],
                    )
                    self.assertEqual(attempts[0].route_id, "static-w")
                    self.assertEqual(attempts[0].executor_ref, "code")
                    self.assertEqual(loaded.ops["b"].status, "accepted")
                    self.assertEqual(result.status, "ready")
                    self.assertEqual(result.value, "b-value")
                    self.assertEqual(result.revision, 3)
                else:
                    first = json.loads(pre_texts[0])
                    self.assertEqual(first["revision"], 1)
                    second = json.loads(pre_texts[1])
                    self.assertEqual(second["revision"], 2)
                    self.assertEqual(
                        second["ops"]["a"]["status"], "accepted"
                    )
                    self.assertEqual(loaded.ops["a"].status, "accepted")
                    self.assertEqual(
                        loaded.ops["a"].output.value, "a-value"
                    )
                    self.assertEqual(loaded.ops["b"].status, "accepted")
                    self.assertEqual(result.status, "ready")
                    self.assertEqual(result.value, "b-value")
                    self.assertEqual(result.revision, 3)
                    attempts = store.attempts(scope, "guard-task")
                    self.assertEqual(
                        [
                            (record.op_id, record.status)
                            for record in attempts
                        ],
                        [("a", "accepted"), ("b", "accepted")],
                    )
                    self.assertEqual(loaded.op_errors, {})
                self.assertEqual(
                    [call["operation"].op_id for call in executor.calls],
                    ["a", "b"],
                )

    def test_fsync_advancing_to_op_deadline_cancels_replace(self):
        clock = ManualClock()
        scope = ExecutionScope("run-1", "W", "fsync-guard")
        a = make_operation(
            "a",
            execution="code",
            verifier_id="v.accept",
            limits=Limits(500, 1),
        )
        task = make_task(
            [a],
            result_ref=OutputRef("a", ""),
            limits=Limits(10_000, 5),
            task_id="fsync-guard-task",
        )
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed(
                "a-value", version="a-stub-1"
            )
        )
        verifier = RecordingVerifier(True)
        runtime = self.make_runtime(
            {"code": executor}, {"v.accept": verifier}, clock, scope=scope
        )
        task_dir = self.store._task_dir(scope, "fsync-guard-task")
        state_path = task_dir / "state.json"
        real_fsync = os.fsync
        fired = {"count": 0}
        pre_texts = []

        def fsync_side_effect(fd):
            is_replace_tmp = (
                state_path.exists()
                and any(
                    path.name.endswith(".tmp")
                    for path in task_dir.iterdir()
                )
            )
            if is_replace_tmp and fired["count"] == 0:
                # Инъекция ровно в fsync временного файла замены снимка:
                # guard вызывается после fsync и обязан увидеть истёкший
                # op_deadline, отменив os.replace.
                pre_texts.append(state_path.read_text(encoding="utf-8"))
                advance_clock_to(clock, 500)
                fired["count"] += 1
            return real_fsync(fd)

        with mock.patch(
            "harness.state.os.fsync", side_effect=fsync_side_effect
        ):
            result = runtime.run(task)

        self.assertEqual(fired["count"], 1)
        self.assertEqual(clock.monotonic_ns(), 500)
        self.assertEqual(len(pre_texts), 1)
        before = json.loads(pre_texts[0])
        self.assertEqual(before["revision"], 1)
        self.assertEqual(before["ops"]["a"]["status"], "pending")
        loaded = self.store.load(scope, "fsync-guard-task")
        self.assertEqual(loaded.ops["a"].status, "failed")
        self.assertIsNone(loaded.ops["a"].output)
        self.assertEqual(
            loaded.op_errors["a"], "deadline_exceeded"
        )
        self.assertEqual(loaded.status, "finished")
        self.assertEqual(loaded.revision, 3)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error, "source_failed")
        self.assertIsNone(result.revision)
        self.assertIsNone(result.value)
        self.assertEqual(
            [call["operation"].op_id for call in executor.calls], ["a"]
        )
        attempts = self.store.attempts(scope, "fsync-guard-task")
        self.assertEqual(
            [
                (
                    record.op_id,
                    record.status,
                    record.calls,
                    record.error,
                    record.executor_version,
                )
                for record in attempts
            ],
            [("a", "failed", 1, "deadline_exceeded", "a-stub-1")],
        )


class PreCallGuardTests(RuntimeTestCase):
    """Guard общего бюджета на per-op commit исходов до вызова."""

    def test_missing_path_pre_call_fsync_crossing_task_deadline_skips(
        self,
    ):
        clock = ManualClock()
        scope = ExecutionScope("run-1", "W", "pre-guard-missing")
        task_id = "pre-guard-task"
        a = make_operation(
            "a",
            execution="code",
            verifier_id="v.accept",
            limits=Limits(1000, 1),
        )
        b = make_operation(
            "b",
            execution="code",
            verifier_id="v.accept",
            depends_on=("a",),
            inputs={"v": {"$ref": {"op_id": "a", "pointer": "/missing"}}},
            input_types={"v": "string"},
            limits=Limits(1000, 1),
        )
        task = make_task(
            [a, b],
            result_ref=OutputRef("b", ""),
            limits=Limits(1000, 5),
            task_id=task_id,
        )
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed(
                {"x": 1}, version="a-stub-1"
            )
        )
        verifier = RecordingVerifier(True)
        runtime = self.make_runtime(
            {"code": executor},
            {"v.accept": verifier},
            clock,
            scope=scope,
        )
        task_dir = self.store._task_dir(scope, task_id)
        state_path = task_dir / "state.json"
        # skip=1: первый fsync замены — commit принятия a, второй —
        # pre-call commit failed(missing_path) операции b.
        patcher, fired, pre_texts = advancing_fsync_patch(
            task_dir, state_path, clock, 1000, skip=1
        )
        with patcher:
            result = runtime.run(task)

        self.assertEqual(fired["fired"], 1)
        self.assertEqual(clock.monotonic_ns(), 1000)
        self.assertEqual(len(pre_texts), 1)
        before = json.loads(pre_texts[0])
        self.assertEqual(before["revision"], 2)
        self.assertEqual(before["ops"]["a"]["status"], "accepted")
        self.assertEqual(before["ops"]["b"]["status"], "pending")
        loaded = self.store.load(scope, task_id)
        self.assertEqual(loaded.ops["a"].status, "accepted")
        self.assertEqual(loaded.ops["b"].status, "skipped")
        self.assertIsNone(loaded.ops["b"].output)
        self.assertEqual(dict(loaded.op_errors), {})
        self.assertEqual(loaded.calls_used, 1)
        self.assertEqual(loaded.status, "finished")
        self.assertEqual(result.status, "skipped")
        self.assertEqual(result.error, "source_skipped")
        attempts = self.store.attempts(scope, task_id)
        self.assertEqual(
            [
                (record.op_id, record.status, record.error)
                for record in attempts
            ],
            [("a", "accepted", None)],
        )
        self.assertEqual(
            [call["operation"].op_id for call in executor.calls], ["a"]
        )

    def test_source_rejected_pre_call_fsync_crossing_task_deadline_blocks(
        self,
    ):
        clock = ManualClock()
        scope = ExecutionScope("run-1", "W", "pre-guard-rejected")
        task_id = "pre-guard-task"
        a = make_operation(
            "a",
            execution="code",
            verifier_id="v.reject",
            limits=Limits(1000, 1),
        )
        b = make_operation(
            "b",
            execution="code",
            verifier_id="v.accept",
            depends_on=("a",),
            limits=Limits(1000, 1),
        )
        task = make_task(
            [a, b],
            result_ref=OutputRef("b", ""),
            limits=Limits(1000, 5),
            task_id=task_id,
        )
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed(
                "a-value", version="a-stub-1"
            )
        )
        verifier = RecordingVerifier(
            lambda operation, candidate, state: operation.op_id != "a"
        )
        runtime = self.make_runtime(
            {"code": executor},
            {"v.reject": verifier, "v.accept": verifier},
            clock,
            scope=scope,
        )
        task_dir = self.store._task_dir(scope, task_id)
        state_path = task_dir / "state.json"
        # skip=1: первый fsync замены — commit rejected a, второй —
        # pre-call commit blocked(source_rejected) операции b.
        patcher, fired, pre_texts = advancing_fsync_patch(
            task_dir, state_path, clock, 1000, skip=1
        )
        with patcher:
            result = runtime.run(task)

        self.assertEqual(fired["fired"], 1)
        self.assertEqual(clock.monotonic_ns(), 1000)
        before = json.loads(pre_texts[0])
        self.assertEqual(before["ops"]["a"]["status"], "rejected")
        self.assertEqual(before["ops"]["b"]["status"], "pending")
        loaded = self.store.load(scope, task_id)
        self.assertEqual(loaded.ops["a"].status, "rejected")
        self.assertEqual(loaded.ops["b"].status, "blocked")
        self.assertIsNone(loaded.ops["b"].output)
        self.assertEqual(
            dict(loaded.op_errors), {"b": "dependency_not_accepted"}
        )
        self.assertEqual(loaded.calls_used, 1)
        self.assertEqual(result.status, "blocked")
        self.assertEqual(result.error, "source_blocked")
        attempts = self.store.attempts(scope, task_id)
        self.assertEqual(
            [
                (record.op_id, record.status, record.error)
                for record in attempts
            ],
            [("a", "rejected", None)],
        )
        self.assertEqual(
            [call["operation"].op_id for call in executor.calls], ["a"]
        )

    def _run_single_op_guard_case(
        self, *, block_id, router, executors, verifiers, verifier_id
    ):
        clock = ManualClock()
        scope = ExecutionScope("run-1", "W", block_id)
        task_id = "pre-guard-task"
        a = make_operation(
            "a",
            execution="code",
            verifier_id=verifier_id,
            limits=Limits(1000, 1),
        )
        task = make_task(
            [a],
            result_ref=OutputRef("a", ""),
            limits=Limits(1000, 5),
            task_id=task_id,
        )
        runtime = self.make_runtime(
            executors,
            verifiers,
            clock,
            router=router,
            scope=scope,
        )
        task_dir = self.store._task_dir(scope, task_id)
        state_path = task_dir / "state.json"
        # skip=0: первый fsync замены — сам pre-call commit операции a.
        patcher, fired, pre_texts = advancing_fsync_patch(
            task_dir, state_path, clock, 1000
        )
        with patcher:
            result = runtime.run(task)
        self.assertEqual(fired["fired"], 1)
        self.assertEqual(clock.monotonic_ns(), 1000)
        before = json.loads(pre_texts[0])
        self.assertEqual(before["revision"], 1)
        self.assertEqual(before["ops"]["a"]["status"], "pending")
        loaded = self.store.load(scope, task_id)
        self.assertEqual(loaded.ops["a"].status, "skipped")
        self.assertIsNone(loaded.ops["a"].output)
        self.assertEqual(dict(loaded.op_errors), {})
        self.assertEqual(loaded.calls_used, 0)
        self.assertEqual(loaded.status, "finished")
        self.assertEqual(result.status, "skipped")
        self.assertEqual(result.error, "source_skipped")
        self.assertEqual(self.store.attempts(scope, task_id), ())
        return scope, task_id, loaded

    def test_route_error_pre_call_fsync_crossing_task_deadline_skips(
        self,
    ):
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed("a-value")
        )
        verifier = RecordingVerifier(True)
        self._run_single_op_guard_case(
            block_id="pre-guard-route",
            router=StaticRouter({"llm"}, {"primary"}),
            executors={"code": executor},
            verifiers={"v.accept": verifier},
            verifier_id="v.accept",
        )

    def test_missing_executor_pre_call_fsync_crossing_task_deadline_skips(
        self,
    ):
        verifier = RecordingVerifier(True)
        scope, task_id, loaded = self._run_single_op_guard_case(
            block_id="pre-guard-executor",
            router=StaticRouter({"code", "tool", "llm"}, {"primary"}),
            executors={},
            verifiers={"v.accept": verifier},
            verifier_id="v.accept",
        )
        self.assertEqual(loaded.ops["a"].status, "skipped")
        self.assertEqual(verifier.calls, [])

    def test_missing_verifier_pre_call_fsync_crossing_task_deadline_skips(
        self,
    ):
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed("a-value")
        )
        verifier = RecordingVerifier(True)
        self._run_single_op_guard_case(
            block_id="pre-guard-verifier",
            router=StaticRouter({"code", "tool", "llm"}, {"primary"}),
            executors={"code": executor},
            verifiers={"v.accept": verifier},
            verifier_id="v.missing",
        )


class PostCallGuardTests(RuntimeTestCase):
    """Guard срока операции на per-op commit исходов после вызова."""

    def _run_single_op_case(
        self,
        *,
        block_id,
        target_ns,
        executor_result,
        verifier_accepted,
    ):
        clock = ManualClock()
        scope = ExecutionScope("run-1", "W", block_id)
        task_id = "post-guard-task"
        a = make_operation(
            "a",
            execution="code",
            verifier_id="v.accept",
            limits=Limits(500, 1),
        )
        task = make_task(
            [a],
            result_ref=OutputRef("a", ""),
            limits=Limits(10_000, 5),
            task_id=task_id,
        )
        executor = RecordingExecutor(
            lambda operation, prepared, env: executor_result
        )
        verifier = RecordingVerifier(verifier_accepted)
        runtime = self.make_runtime(
            {"code": executor},
            {"v.accept": verifier},
            clock,
            scope=scope,
        )
        task_dir = self.store._task_dir(scope, task_id)
        state_path = task_dir / "state.json"
        patcher, fired, pre_texts = advancing_fsync_patch(
            task_dir, state_path, clock, target_ns
        )
        with patcher:
            result = runtime.run(task)
        self.assertEqual(fired["fired"], 1)
        self.assertEqual(clock.monotonic_ns(), target_ns)
        before = json.loads(pre_texts[0])
        self.assertEqual(before["revision"], 1)
        self.assertEqual(before["ops"]["a"]["status"], "pending")
        loaded = self.store.load(scope, task_id)
        attempts = self.store.attempts(scope, task_id)
        return loaded, result, attempts, executor, verifier

    def test_rejected_post_call_fsync_crossing_op_deadline(self):
        # 499 — до границы op_deadline, 500 — равенство (>=): guard
        # отменяет rejected-commit и даёт failed deadline_exceeded.
        for target_ns, expected_status in ((499, "rejected"), (500, "failed")):
            with self.subTest(target_ns=target_ns):
                loaded, result, attempts, executor, verifier = (
                    self._run_single_op_case(
                        block_id="post-guard-rejected-" + str(target_ns),
                        target_ns=target_ns,
                        executor_result=completed(
                            "a-value", version="a-stub-1"
                        ),
                        verifier_accepted=False,
                    )
                )
                self.assertEqual(len(executor.calls), 1)
                self.assertEqual(len(verifier.calls), 1)
                self.assertEqual(loaded.status, "finished")
                if expected_status == "rejected":
                    self.assertEqual(loaded.ops["a"].status, "rejected")
                    self.assertEqual(dict(loaded.op_errors), {})
                    self.assertEqual(
                        [
                            (
                                record.op_id,
                                record.status,
                                record.calls,
                                record.error,
                                record.executor_version,
                            )
                            for record in attempts
                        ],
                        [("a", "rejected", 1, None, "a-stub-1")],
                    )
                    self.assertEqual(result.status, "rejected")
                    self.assertEqual(result.error, "source_rejected")
                else:
                    self.assertEqual(loaded.ops["a"].status, "failed")
                    self.assertIsNone(loaded.ops["a"].output)
                    self.assertEqual(
                        dict(loaded.op_errors),
                        {"a": "deadline_exceeded"},
                    )
                    self.assertEqual(
                        [
                            (
                                record.op_id,
                                record.status,
                                record.calls,
                                record.error,
                                record.executor_version,
                            )
                            for record in attempts
                        ],
                        [("a", "failed", 1, "deadline_exceeded",
                          "a-stub-1")],
                    )
                    self.assertEqual(attempts[0].route_id, "static-w")
                    self.assertEqual(result.status, "failed")
                    self.assertEqual(result.error, "source_failed")

    def test_executor_timeout_post_call_fsync_crossing_op_deadline(self):
        loaded, result, attempts, executor, verifier = (
            self._run_single_op_case(
                block_id="post-guard-timeout",
                target_ns=500,
                executor_result=ExecutionResult(
                    status="timeout",
                    value=None,
                    executor_version="t-stub-1",
                ),
                verifier_accepted=True,
            )
        )
        self.assertEqual(len(executor.calls), 1)
        self.assertEqual(verifier.calls, [])
        self.assertEqual(loaded.status, "finished")
        self.assertEqual(loaded.ops["a"].status, "failed")
        self.assertIsNone(loaded.ops["a"].output)
        self.assertEqual(
            dict(loaded.op_errors), {"a": "deadline_exceeded"}
        )
        self.assertEqual(
            [
                (
                    record.op_id,
                    record.status,
                    record.calls,
                    record.error,
                    record.executor_version,
                )
                for record in attempts
            ],
            [("a", "failed", 1, "deadline_exceeded", "t-stub-1")],
        )
        self.assertEqual(attempts[0].route_id, "static-w")
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error, "source_failed")


class PreCallBudgetTests(RuntimeTestCase):
    def make_code_task(self, task_id="budget-task"):
        a = make_operation(
            "a",
            execution="code",
            verifier_id="v.accept",
            limits=Limits(1000, 1),
        )
        return make_task(
            [a],
            result_ref=OutputRef("a", ""),
            limits=Limits(1000, 5),
            task_id=task_id,
        )

    def test_route_error_after_task_deadline_skips_without_record(self):
        # 1000 — равенство task_deadline (>=), 1500 — за границей.
        for target_ns in (1000, 1500):
            with self.subTest(target_ns=target_ns):
                clock = ManualClock()
                scope = ExecutionScope(
                    "run-1", "W", "route-expired-" + str(target_ns)
                )
                router = ExpiringRouter(
                    StaticRouter({"code", "tool", "llm"}, {"primary"}),
                    clock,
                    target_ns,
                    op_id="a",
                )
                executor = RecordingExecutor(
                    lambda operation, prepared, env: completed("a-value")
                )
                verifier = RecordingVerifier(True)
                runtime = self.make_runtime(
                    {"code": executor},
                    {"v.accept": verifier},
                    clock,
                    router=router,
                    scope=scope,
                )
                result = runtime.run(self.make_code_task())
                loaded = self.store.load(scope, "budget-task")

                self.assertEqual(loaded.ops["a"].status, "skipped")
                self.assertEqual(dict(loaded.op_errors), {})
                self.assertEqual(loaded.calls_used, 0)
                self.assertEqual(loaded.status, "finished")
                self.assertEqual(loaded.result, result)
                self.assertEqual(result.status, "skipped")
                self.assertEqual(result.error, "source_skipped")
                self.assertIsNone(result.revision)
                self.assertIsNone(result.value)
                self.assertEqual(
                    self.store.attempts(scope, "budget-task"), ()
                )
                self.assertEqual(executor.calls, [])
                self.assertEqual(verifier.calls, [])
                self.assertEqual(clock.monotonic_ns(), target_ns)

    def test_missing_executor_or_verifier_after_task_deadline_skips(self):
        cases = (
            (
                "missing_executor",
                make_operation(
                    "a",
                    execution="llm",
                    verifier_id="v.accept",
                    limits=Limits(10_000, 1),
                ),
                {"llm", "code"},
                {"code"},
                {"v.accept"},
            ),
            (
                "missing_verifier",
                make_operation(
                    "a",
                    execution="code",
                    verifier_id="v.missing",
                    limits=Limits(10_000, 1),
                ),
                {"code"},
                {"code"},
                {"v.accept"},
            ),
        )
        for name, operation, router_executors, runtime_executors, verifiers in cases:
            with self.subTest(case=name):
                clock = ManualClock()
                scope = ExecutionScope("run-1", "W", "missing-" + name)
                router = AdvancingRouter(
                    StaticRouter(router_executors, {"primary"}),
                    clock,
                    1500,
                    op_id="a",
                )
                executor = RecordingExecutor(
                    lambda operation, prepared, env: completed("a-value")
                )
                verifier = RecordingVerifier(True)
                task = make_task(
                    [operation],
                    result_ref=OutputRef("a", ""),
                    limits=Limits(1000, 5),
                    task_id="missing-task",
                )
                executors_map = {
                    key: executor for key in runtime_executors
                }
                verifiers_map = {
                    key: verifier for key in verifiers
                }
                runtime = self.make_runtime(
                    executors_map,
                    verifiers_map,
                    clock,
                    router=router,
                    scope=scope,
                )
                result = runtime.run(task)
                loaded = self.store.load(scope, "missing-task")

                self.assertEqual(loaded.ops["a"].status, "skipped")
                self.assertEqual(dict(loaded.op_errors), {})
                self.assertEqual(loaded.calls_used, 0)
                self.assertEqual(
                    self.store.attempts(scope, "missing-task"), ()
                )
                self.assertEqual(executor.calls, [])
                self.assertEqual(verifier.calls, [])
                self.assertEqual(result.status, "skipped")
                self.assertEqual(result.error, "source_skipped")

    def test_missing_executor_with_live_budget_fails_unavailable(self):
        clock = ManualClock()
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        task = make_task(
            [a],
            result_ref=OutputRef("a", ""),
            limits=Limits(10_000, 5),
        )
        verifier = RecordingVerifier(True)
        runtime = self.make_runtime(
            {}, {"v.accept": verifier}, clock
        )
        result = runtime.run(task)
        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.ops["a"].status, "failed")
        self.assertEqual(loaded.op_errors["a"], "unavailable")
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error, "source_failed")
        attempts = self.store.attempts(self.scope, "task-1")
        self.assertEqual(
            [
                (record.op_id, record.status, record.calls,
                 record.error, record.route_id)
                for record in attempts
            ],
            [("a", "failed", 0, "unavailable", "static-w")],
        )


class InputBudgetTests(RuntimeTestCase):
    def test_missing_path_after_task_deadline_skips_without_record(self):
        # 1000 — равенство task_deadline (>=), 1500 — за границей.
        for target_ns in (1000, 1500):
            with self.subTest(target_ns=target_ns):
                clock = ManualClock()
                scope = ExecutionScope(
                    "run-1", "W", "input-missing-" + str(target_ns)
                )
                a = make_operation(
                    "a",
                    execution="code",
                    verifier_id="v.accept",
                    limits=Limits(1000, 1),
                )
                b = make_operation(
                    "b",
                    execution="code",
                    verifier_id="v.accept",
                    depends_on=("a",),
                    inputs={
                        "v": {"$ref": {"op_id": "a", "pointer": "/missing"}}
                    },
                    input_types={"v": "string"},
                    limits=Limits(1000, 1),
                )
                task = make_task(
                    [a, b],
                    result_ref=OutputRef("b", ""),
                    limits=Limits(1000, 5),
                    task_id="input-budget-task",
                )
                executor = RecordingExecutor(
                    lambda operation, prepared, env: completed(
                        {"x": 1}, version="a-stub-1"
                    )
                )
                verifier = RecordingVerifier(True)
                runtime = self.make_runtime(
                    {"code": executor},
                    {"v.accept": verifier},
                    clock,
                    scope=scope,
                )
                with mock.patch(
                    "harness.runtime.resolve_inputs",
                    advancing_resolve(clock, target_ns, op_id="b"),
                ):
                    result = runtime.run(task)
                loaded = self.store.load(scope, "input-budget-task")

                self.assertEqual(clock.monotonic_ns(), target_ns)
                self.assertEqual(loaded.ops["a"].status, "accepted")
                self.assertEqual(loaded.ops["b"].status, "skipped")
                self.assertEqual(dict(loaded.op_errors), {})
                self.assertEqual(loaded.calls_used, 1)
                self.assertEqual(result.status, "skipped")
                self.assertEqual(result.error, "source_skipped")
                self.assertEqual(result.source, OutputRef("b", ""))
                self.assertIsNone(result.revision)
                self.assertIsNone(result.value)
                self.assertEqual(
                    [call["operation"].op_id for call in executor.calls],
                    ["a"],
                )
                self.assertEqual(
                    [call["operation"].op_id for call in verifier.calls],
                    ["a"],
                )
                attempts = self.store.attempts(
                    scope, "input-budget-task"
                )
                self.assertEqual(
                    [(record.op_id, record.status) for record in attempts],
                    [("a", "accepted")],
                )

    def test_source_rejected_after_task_deadline_blocks_without_record(
        self,
    ):
        for target_ns in (1000, 1500):
            with self.subTest(target_ns=target_ns):
                clock = ManualClock()
                scope = ExecutionScope(
                    "run-1", "W", "input-rejected-" + str(target_ns)
                )
                a = make_operation(
                    "a",
                    execution="code",
                    verifier_id="v.reject",
                    limits=Limits(1000, 1),
                )
                b = make_operation(
                    "b",
                    execution="code",
                    verifier_id="v.accept",
                    depends_on=("a",),
                    limits=Limits(1000, 1),
                )
                task = make_task(
                    [a, b],
                    result_ref=OutputRef("b", ""),
                    limits=Limits(1000, 5),
                    task_id="input-budget-task",
                )
                executor = RecordingExecutor(
                    lambda operation, prepared, env: completed(
                        "a-value", version="a-stub-1"
                    )
                )
                verifier = RecordingVerifier(
                    lambda operation, candidate, state: (
                        operation.op_id != "a"
                    )
                )
                runtime = self.make_runtime(
                    {"code": executor},
                    {"v.reject": verifier, "v.accept": verifier},
                    clock,
                    scope=scope,
                )
                with mock.patch(
                    "harness.runtime.resolve_inputs",
                    advancing_resolve(clock, target_ns, op_id="b"),
                ):
                    result = runtime.run(task)
                loaded = self.store.load(scope, "input-budget-task")

                self.assertEqual(clock.monotonic_ns(), target_ns)
                self.assertEqual(loaded.ops["a"].status, "rejected")
                self.assertEqual(loaded.ops["b"].status, "blocked")
                self.assertEqual(
                    dict(loaded.op_errors),
                    {"b": "dependency_not_accepted"},
                )
                self.assertEqual(loaded.calls_used, 1)
                self.assertEqual(result.status, "blocked")
                self.assertEqual(result.error, "source_blocked")
                self.assertEqual(result.source, OutputRef("b", ""))
                self.assertEqual(
                    [call["operation"].op_id for call in executor.calls],
                    ["a"],
                )
                attempts = self.store.attempts(
                    scope, "input-budget-task"
                )
                self.assertEqual(
                    [(record.op_id, record.status) for record in attempts],
                    [("a", "rejected")],
                )

    def test_fatal_input_error_still_fail_closed_with_exhausted_budget(
        self,
    ):
        clock = ManualClock()
        store = TamperingStore(self.root)
        store.tamper = lambda ops: ops.__setitem__(
            "a", OpOutcome("pending")
        )
        scope = ExecutionScope("run-1", "W", "input-fatal-budget")
        a = make_operation(
            "a",
            execution="code",
            verifier_id="v.accept",
            limits=Limits(1000, 1),
        )
        b = make_operation(
            "b",
            execution="code",
            verifier_id="v.accept",
            depends_on=("a",),
            limits=Limits(1000, 1),
        )
        task = make_task(
            [a, b],
            result_ref=OutputRef("b", ""),
            limits=Limits(1000, 5),
            task_id="input-budget-task",
        )
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed(
                "a-value", version="a-stub-1"
            )
        )
        verifier = RecordingVerifier(True)
        runtime = Runtime(
            store,
            scope,
            StaticRouter({"code", "tool", "llm"}, {"primary"}),
            {"code": executor},
            {"v.accept": verifier},
            clock=clock,
        )
        with mock.patch(
            "harness.runtime.resolve_inputs",
            advancing_resolve(clock, 1500, op_id="b"),
        ):
            with self.assertRaises(ContractError) as ctx:
                runtime.run(task)
        self.assertEqual(ctx.exception.code, "source_pending")

        loaded = store.load(scope, "input-budget-task")
        self.assertEqual(loaded.status, "running")
        self.assertEqual(loaded.ops["a"].status, "accepted")
        self.assertEqual(loaded.ops["b"].status, "pending")
        attempts = store.attempts(scope, "input-budget-task")
        self.assertEqual(
            [
                (record.op_id, record.status, record.error)
                for record in attempts
            ],
            [
                ("a", "accepted", None),
                ("b", "error", "source_pending"),
            ],
        )

    def test_fatal_input_error_invalid_outcome_with_exhausted_budget(
        self,
    ):
        clock = ManualClock()
        store = TamperingStore(self.root)
        store.tamper = lambda ops: ops.__setitem__("a", object())
        scope = ExecutionScope("run-1", "W", "input-fatal-invalid")
        a = make_operation(
            "a",
            execution="code",
            verifier_id="v.accept",
            limits=Limits(1000, 1),
        )
        b = make_operation(
            "b",
            execution="code",
            verifier_id="v.accept",
            depends_on=("a",),
            limits=Limits(1000, 1),
        )
        task = make_task(
            [a, b],
            result_ref=OutputRef("b", ""),
            limits=Limits(1000, 5),
            task_id="input-budget-task",
        )
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed(
                "a-value", version="a-stub-1"
            )
        )
        verifier = RecordingVerifier(True)
        runtime = Runtime(
            store,
            scope,
            StaticRouter({"code", "tool", "llm"}, {"primary"}),
            {"code": executor},
            {"v.accept": verifier},
            clock=clock,
        )
        with mock.patch(
            "harness.runtime.resolve_inputs",
            advancing_resolve(clock, 1500, op_id="b"),
        ):
            with self.assertRaises(ContractError) as ctx:
                runtime.run(task)
        self.assertEqual(ctx.exception.code, "invalid_outcome")

        loaded = store.load(scope, "input-budget-task")
        self.assertEqual(loaded.status, "running")
        self.assertEqual(loaded.ops["a"].status, "accepted")
        self.assertEqual(loaded.ops["b"].status, "pending")
        attempts = store.attempts(scope, "input-budget-task")
        self.assertEqual(
            [
                (record.op_id, record.status, record.error)
                for record in attempts
            ],
            [
                ("a", "accepted", None),
                ("b", "error", "invalid_outcome"),
            ],
        )


class PostVerifierDeadlineTests(RuntimeTestCase):
    def test_all_verifier_branches_respect_op_deadline(self):
        def run_case(name, verifier_factory):
            clock = ManualClock()
            scope = ExecutionScope("run-1", "W", "post-verifier-" + name)
            a = make_operation(
                "a",
                execution="code",
                verifier_id="v.accept",
                limits=Limits(500, 1),
            )
            b = make_operation(
                "b",
                execution="code",
                verifier_id="v.accept",
                limits=Limits(1000, 1),
            )
            task = make_task(
                [a, b],
                result_ref=OutputRef("b", ""),
                limits=Limits(10_000, 5),
                task_id="post-verifier-task",
            )
            executor = RecordingExecutor(
                lambda operation, prepared, env: completed(
                    operation.op_id + "-value",
                    version=operation.op_id + "-stub-1",
                )
            )
            verifier = verifier_factory(clock)
            runtime = self.make_runtime(
                {"code": executor},
                {"v.accept": verifier},
                clock,
                scope=scope,
            )
            result = runtime.run(task)
            loaded = self.store.load(
                scope, "post-verifier-task"
            )
            self.assertEqual(loaded.ops["a"].status, "failed")
            self.assertIsNone(loaded.ops["a"].output)
            self.assertEqual(loaded.ops["b"].status, "accepted")
            self.assertEqual(
                loaded.op_errors["a"], "deadline_exceeded"
            )
            self.assertNotIn("b", loaded.op_errors)
            self.assertEqual(result.status, "ready")
            self.assertEqual(result.value, "b-value")
            attempts = self.store.attempts(
                scope, "post-verifier-task"
            )
            self.assertEqual(
                [
                    (
                        record.op_id,
                        record.status,
                        record.calls,
                        record.error,
                        record.executor_version,
                    )
                    for record in attempts
                ],
                [
                    ("a", "failed", 1, "deadline_exceeded", "a-stub-1"),
                    ("b", "accepted", 1, None, "b-stub-1"),
                ],
            )
            self.assertEqual(attempts[0].route_id, "static-w")

        cases = (
            (
                "rejected",
                lambda clock: AdvancingVerifier(
                    RecordingVerifier(
                        lambda operation, candidate, state: (
                            operation.op_id != "a"
                        )
                    ),
                    clock,
                    500,
                    op_id="a",
                ),
            ),
            (
                "verifier_exception",
                lambda clock: AdvancingBadVerifier(
                    RecordingVerifier(True),
                    clock,
                    500,
                    "exception",
                    op_id="a",
                ),
            ),
            (
                "invalid_verdict",
                lambda clock: AdvancingBadVerifier(
                    RecordingVerifier(True),
                    clock,
                    500,
                    "invalid_verdict",
                    op_id="a",
                ),
            ),
        )
        for name, factory in cases:
            with self.subTest(case=name):
                run_case(name, factory)


class FinalizationTests(RuntimeTestCase):
    def test_sink_append_fail_propagates_without_second_record(self):
        clock = ManualClock()
        store = SinkAppendThenFailStore(self.root)
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        task = make_task([a], result_ref=OutputRef("a", ""))
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed(
                "a-value", version="a-stub-1"
            )
        )
        verifier = RecordingVerifier(True)
        runtime = Runtime(
            store,
            self.scope,
            StaticRouter({"code", "tool", "llm"}, {"primary"}),
            {"code": executor},
            {"v.accept": verifier},
            clock=clock,
        )
        with self.assertRaises(RuntimeError) as ctx:
            runtime.run(task)
        self.assertEqual(str(ctx.exception), "sink failed after append")

        self.assertEqual(store.sink_calls, 1)
        loaded = store.load(self.scope, "task-1")
        self.assertEqual(loaded.revision, 2)
        self.assertEqual(loaded.status, "running")
        self.assertEqual(loaded.calls_used, 1)
        self.assertEqual(loaded.ops["a"].status, "accepted")
        self.assertEqual(loaded.ops["a"].output.revision, 2)
        self.assertEqual(loaded.ops["a"].output.value, "a-value")
        attempts = store.attempts(self.scope, "task-1")
        self.assertEqual(len(attempts), 1)
        self.assertEqual(
            (
                attempts[0].op_id,
                attempts[0].attempt,
                attempts[0].status,
                attempts[0].calls,
                attempts[0].error,
            ),
            ("a", 1, "accepted", 1, None),
        )
        self.assertEqual(len(executor.calls), 1)
        self.assertEqual(len(verifier.calls), 1)

    def test_serialization_failure_on_failed_commit_records_once(self):
        clock = ManualClock()
        store = SerializationFailingStore(self.root)
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        task = make_task([a], result_ref=OutputRef("a", ""))
        executor = RecordingExecutor(
            lambda operation, prepared, env: ExecutionResult(
                status="timeout",
                value=None,
                executor_version="t-stub-1",
            )
        )
        verifier = RecordingVerifier(True)
        runtime = Runtime(
            store,
            self.scope,
            StaticRouter({"code", "tool", "llm"}, {"primary"}),
            {"code": executor},
            {"v.accept": verifier},
            clock=clock,
        )
        with self.assertRaises(ContractError) as ctx:
            runtime.run(task)
        self.assertEqual(ctx.exception.code, "serialization_failed")

        loaded = store.load(self.scope, "task-1")
        self.assertEqual(loaded.revision, 1)
        self.assertEqual(loaded.status, "running")
        self.assertEqual(loaded.calls_used, 0)
        self.assertEqual(loaded.ops["a"].status, "pending")
        attempts = store.attempts(self.scope, "task-1")
        self.assertEqual(len(attempts), 1)
        record = attempts[0]
        self.assertEqual(
            (
                record.op_id,
                record.status,
                record.calls,
                record.error,
                record.executor_version,
            ),
            ("a", "error", 1, "serialization_failed", "t-stub-1"),
        )
        self.assertEqual(record.route_id, "static-w")
        self.assertEqual(record.executor_ref, "code")
        self.assertEqual(len(executor.calls), 1)

    def test_router_contract_error_is_recorded_and_propagated(self):
        clock = ManualClock()
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        task = make_task([a], result_ref=OutputRef("a", ""))
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed("a-value")
        )
        verifier = RecordingVerifier(True)
        router = StaticRouter(
            {"code", "tool", "llm"}, {"primary"}, policy_id=1
        )
        runtime = self.make_runtime(
            {"code": executor},
            {"v.accept": verifier},
            clock,
            router=router,
        )
        with self.assertRaises(ContractError) as ctx:
            runtime.run(task)
        self.assertEqual(ctx.exception.code, "invalid_shape")

        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.status, "running")
        self.assertEqual(loaded.revision, 1)
        self.assertEqual(loaded.ops["a"].status, "pending")
        self.assertEqual(executor.calls, [])
        attempts = self.store.attempts(self.scope, "task-1")
        self.assertEqual(len(attempts), 1)
        record = attempts[0]
        self.assertEqual(
            (
                record.op_id,
                record.status,
                record.calls,
                record.error,
            ),
            ("a", "error", 0, "invalid_shape"),
        )
        self.assertIsNone(record.route_id)
        self.assertIsNone(record.executor_ref)
        self.assertIsNone(record.backend_ref)
        self.assertIsNone(record.executor_version)

    def test_router_returning_non_decision_is_internal_error(self):
        clock = ManualClock()
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        task = make_task([a], result_ref=OutputRef("a", ""))
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed("a-value")
        )
        verifier = RecordingVerifier(True)
        runtime = self.make_runtime(
            {"code": executor},
            {"v.accept": verifier},
            clock,
            router=BadDecisionRouter(),
        )
        with self.assertRaises(ContractError) as ctx:
            runtime.run(task)
        self.assertEqual(ctx.exception.code, "internal_error")

        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.status, "running")
        self.assertEqual(loaded.revision, 1)
        self.assertEqual(loaded.ops["a"].status, "pending")
        self.assertEqual(executor.calls, [])
        attempts = self.store.attempts(self.scope, "task-1")
        self.assertEqual(len(attempts), 1)
        record = attempts[0]
        self.assertEqual(
            (
                record.op_id,
                record.status,
                record.calls,
                record.error,
            ),
            ("a", "error", 0, "internal_error"),
        )
        self.assertIsNone(record.route_id)
        self.assertIsNone(record.executor_ref)
        self.assertIsNone(record.backend_ref)
        self.assertIsNone(record.executor_version)


    def test_error_record_failure_does_not_mask_unexpected_exception(
        self,
    ):
        clock = ManualClock()
        store = ErrorRecordFailingStore(self.root)
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        task = make_task([a], result_ref=OutputRef("a", ""))
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed("a-value")
        )
        verifier = RecordingVerifier(True)
        runtime = Runtime(
            store,
            self.scope,
            RaisingRouter(),
            {"code": executor},
            {"v.accept": verifier},
            clock=clock,
        )
        with self.assertRaises(ContractError) as ctx:
            runtime.run(task)
        self.assertEqual(ctx.exception.code, "internal_error")
        self.assertEqual(store.error_record_calls, 1)
        self.assertEqual(store.attempts(self.scope, "task-1"), ())
        loaded = store.load(self.scope, "task-1")
        self.assertEqual(loaded.revision, 1)
        self.assertEqual(loaded.status, "running")
        self.assertEqual(loaded.ops["a"].status, "pending")
        self.assertEqual(executor.calls, [])
        self.assertFalse(
            (
                store._task_dir(self.scope, "task-1") / "lease.lock"
            ).exists()
        )

    def test_error_record_failure_does_not_mask_primary_state_error(
        self,
    ):
        clock = ManualClock()
        store = FailedCommitAndErrorRecordStore(self.root)
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        task = make_task([a], result_ref=OutputRef("a", ""))
        executor = RecordingExecutor(
            lambda operation, prepared, env: ExecutionResult(
                status="timeout",
                value=None,
                executor_version="t-stub-1",
            )
        )
        verifier = RecordingVerifier(True)
        runtime = Runtime(
            store,
            self.scope,
            StaticRouter({"code", "tool", "llm"}, {"primary"}),
            {"code": executor},
            {"v.accept": verifier},
            clock=clock,
        )
        with self.assertRaises(StateError) as ctx:
            runtime.run(task)
        self.assertEqual(ctx.exception.code, "revision_conflict")
        self.assertEqual(store.error_record_calls, 1)
        self.assertEqual(store.attempts(self.scope, "task-1"), ())
        loaded = store.load(self.scope, "task-1")
        self.assertEqual(loaded.revision, 1)
        self.assertEqual(loaded.status, "running")
        self.assertEqual(loaded.ops["a"].status, "pending")
        self.assertEqual(len(executor.calls), 1)
        self.assertFalse(
            (
                store._task_dir(self.scope, "task-1") / "lease.lock"
            ).exists()
        )

    def test_error_record_failure_does_not_mask_primary_contract_error(
        self,
    ):
        clock = ManualClock()
        store = ErrorRecordFailingStore(self.root)
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        task = make_task([a], result_ref=OutputRef("a", ""))
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed("a-value")
        )
        verifier = RecordingVerifier(True)
        router = StaticRouter(
            {"code", "tool", "llm"}, {"primary"}, policy_id=1
        )
        runtime = Runtime(
            store,
            self.scope,
            router,
            {"code": executor},
            {"v.accept": verifier},
            clock=clock,
        )
        with self.assertRaises(ContractError) as ctx:
            runtime.run(task)
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(store.error_record_calls, 1)
        self.assertEqual(store.attempts(self.scope, "task-1"), ())
        loaded = store.load(self.scope, "task-1")
        self.assertEqual(loaded.revision, 1)
        self.assertEqual(loaded.status, "running")
        self.assertEqual(loaded.ops["a"].status, "pending")
        self.assertEqual(executor.calls, [])
        self.assertFalse(
            (
                store._task_dir(self.scope, "task-1") / "lease.lock"
            ).exists()
        )


class FsBoundaryRefusalTests(RuntimeTestCase):
    """Отказ ФС-границы на commit вне per-op блока (терминализация/finish)."""

    def test_terminalization_commit_fsync_enospc_is_io_error(self):
        # Часы: первый вызов (расчёт task_deadline) возвращает 0, далее
        # бюджет задачи уже исчерпан до первой операции. Единственный
        # commit снимка после create — терминализация (без per-op commit).
        class JumpClock:
            def __init__(self):
                self.calls = 0

            def monotonic_ns(self):
                self.calls += 1
                return 0 if self.calls == 1 else 2000

        clock = JumpClock()
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        task = make_task(
            [a],
            result_ref=OutputRef("a", ""),
            limits=Limits(1000, 1),
        )
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed("a-value")
        )
        verifier = RecordingVerifier(True)
        runtime = self.make_runtime(
            {"code": executor}, {"v.accept": verifier}, clock
        )
        task_dir = self.store._task_dir(self.scope, "task-1")
        # fsync №0 — атомарный create, №1 — терминализационный commit.
        patcher, state = failing_tmp_fsync_patch(task_dir, fail_on=1)
        with patcher:
            with self.assertRaises(StateError) as ctx:
                runtime.run(task)
        self.assertEqual(ctx.exception.code, "io_error")

        # Снимок до отказа не изменён: ревизия 1, все pending, байты те же.
        self.assertIsNotNone(state["pre_text"])
        state_path = task_dir / "state.json"
        self.assertEqual(
            state_path.read_text(encoding="utf-8"), state["pre_text"]
        )
        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.revision, 1)
        self.assertEqual(loaded.status, "running")
        self.assertEqual(loaded.calls_used, 0)
        self.assertEqual(loaded.ops["a"].status, "pending")
        self.assertIsNone(loaded.result)
        # Новой записи попытки нет, temp и lock убраны контекстом.
        self.assertEqual(self.store.attempts(self.scope, "task-1"), ())
        self.assertEqual(executor.calls, [])
        self.assertEqual(verifier.calls, [])
        self.assertFalse((task_dir / "lease.lock").exists())
        self.assertEqual(
            sorted(path.name for path in task_dir.iterdir()),
            ["state.json"],
        )

    def test_finish_commit_fsync_enospc_is_io_error(self):
        clock = ManualClock()
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        task = make_task([a], result_ref=OutputRef("a", ""))
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed(
                "a-value", version="a-stub-1"
            )
        )
        verifier = RecordingVerifier(True)
        runtime = self.make_runtime(
            {"code": executor}, {"v.accept": verifier}, clock
        )
        task_dir = self.store._task_dir(self.scope, "task-1")
        # fsync №0 — атомарный create, №1 — per-op commit accepted
        # (ревизия 2), №2 — finish commit.
        patcher, state = failing_tmp_fsync_patch(task_dir, fail_on=2)
        with patcher:
            with self.assertRaises(StateError) as ctx:
                runtime.run(task)
        self.assertEqual(ctx.exception.code, "io_error")

        # Снимок остался на ревизии 2 (accepted, running), байты до отказа.
        self.assertIsNotNone(state["pre_text"])
        state_path = task_dir / "state.json"
        self.assertEqual(
            state_path.read_text(encoding="utf-8"), state["pre_text"]
        )
        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.revision, 2)
        self.assertEqual(loaded.status, "running")
        self.assertIsNone(loaded.result)
        self.assertEqual(loaded.calls_used, 1)
        self.assertEqual(loaded.ops["a"].status, "accepted")
        self.assertEqual(loaded.ops["a"].output.revision, 2)
        self.assertEqual(loaded.ops["a"].output.value, "a-value")
        # Новой записи попытки нет: одна запись accepted до отказа.
        attempts = self.store.attempts(self.scope, "task-1")
        self.assertEqual(len(attempts), 1)
        self.assertEqual(
            (attempts[0].op_id, attempts[0].status, attempts[0].error),
            ("a", "accepted", None),
        )
        self.assertEqual(len(executor.calls), 1)
        # Temp и lock убраны контекстным менеджером.
        self.assertFalse((task_dir / "lease.lock").exists())
        self.assertEqual(
            sorted(path.name for path in task_dir.iterdir()),
            ["attempts.jsonl", "state.json"],
        )


class LockCorruptionRuntimeTests(RuntimeTestCase):
    """Повреждённый lock в ходе run — lease_lost, не сырой RecursionError."""

    def test_corrupt_lock_during_run_is_lease_lost_not_recursion_error(self):
        clock = ManualClock()
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        task = make_task([a], result_ref=OutputRef("a", ""))
        task_dir = self.store._task_dir(self.scope, "task-1")
        lock_path = task_dir / "lease.lock"

        class CorruptingVerifier(RecordingVerifier):
            def verify(self, operation, candidate, state):
                lock_path.write_text("[" * 2000, encoding="utf-8")
                return super().verify(operation, candidate, state)

        executor = RecordingExecutor(
            lambda operation, prepared, env: completed("a-value")
        )
        verifier = CorruptingVerifier(True)
        runtime = self.make_runtime(
            {"code": executor}, {"v.accept": verifier}, clock
        )
        with self.assertRaises(StateError) as ctx:
            runtime.run(task)
        self.assertEqual(ctx.exception.code, "lease_lost")
        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.revision, 1)
        self.assertEqual(loaded.ops["a"].status, "pending")
        self.assertIsNone(loaded.result)
        self.assertEqual(self.store.attempts(self.scope, "task-1"), ())
        self.assertEqual(len(executor.calls), 1)
        # release не смог разобрать повреждённый lock: остаточный файл.
        self.assertTrue(lock_path.exists())


class PristineTests(RuntimeTestCase):
    def test_foreign_commit_handoff_before_lease_is_task_not_pristine(self):
        clock = ManualClock()
        store = HandoffStore(self.root)
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        task = make_task([a], result_ref=OutputRef("a", ""))
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed("a-value")
        )
        verifier = RecordingVerifier(True)
        runtime = Runtime(
            store,
            self.scope,
            StaticRouter({"code", "tool", "llm"}, {"primary"}),
            {"code": executor},
            {"v.accept": verifier},
            clock=clock,
        )
        with self.assertRaises(StateError) as ctx:
            runtime.run(task)
        self.assertEqual(ctx.exception.code, "task_not_pristine")

        self.assertEqual(executor.calls, [])
        self.assertEqual(verifier.calls, [])
        self.assertEqual(
            self.store.attempts(self.scope, "task-1"), ()
        )
        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.revision, 2)
        self.assertEqual(loaded.calls_used, 1)
        self.assertEqual(loaded.ops["a"].status, "pending")
        self.assertFalse(
            (self.task_dir() / "lease.lock").exists()
        )

    def test_journal_only_handoff_before_lease_is_task_not_pristine(self):
        clock = ManualClock()
        store = JournalHandoffStore(self.root)
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        task = make_task([a], result_ref=OutputRef("a", ""))
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed("a-value")
        )
        verifier = RecordingVerifier(True)
        runtime = Runtime(
            store,
            self.scope,
            StaticRouter({"code", "tool", "llm"}, {"primary"}),
            {"code": executor},
            {"v.accept": verifier},
            clock=clock,
        )
        with self.assertRaises(StateError) as ctx:
            runtime.run(task)
        self.assertEqual(ctx.exception.code, "task_not_pristine")

        self.assertEqual(executor.calls, [])
        self.assertEqual(verifier.calls, [])
        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.revision, 1)
        self.assertEqual(loaded.ops["a"].status, "pending")
        self.assertIsNone(loaded.ops["a"].output)
        self.assertIsNone(loaded.result)
        self.assertEqual(
            self.store.attempts(self.scope, "task-1"),
            (store.foreign_record,),
        )
        self.assertFalse(
            (self.task_dir() / "lease.lock").exists()
        )

    def test_corrupt_journal_before_lease_is_task_not_pristine(self):
        clock = ManualClock()
        store = CorruptJournalStore(self.root)
        a = make_operation(
            "a", execution="code", verifier_id="v.accept"
        )
        task = make_task([a], result_ref=OutputRef("a", ""))
        executor = RecordingExecutor(
            lambda operation, prepared, env: completed("a-value")
        )
        verifier = RecordingVerifier(True)
        runtime = Runtime(
            store,
            self.scope,
            StaticRouter({"code", "tool", "llm"}, {"primary"}),
            {"code": executor},
            {"v.accept": verifier},
            clock=clock,
        )
        with self.assertRaises(StateError) as ctx:
            runtime.run(task)
        self.assertEqual(ctx.exception.code, "task_not_pristine")

        self.assertEqual(executor.calls, [])
        self.assertEqual(verifier.calls, [])
        loaded = store.load(self.scope, "task-1")
        self.assertEqual(loaded.revision, 1)
        self.assertEqual(loaded.status, "running")
        self.assertEqual(loaded.calls_used, 0)
        self.assertEqual(loaded.ops["a"].status, "pending")
        self.assertIsNone(loaded.ops["a"].output)
        self.assertIsNone(loaded.result)
        journal = self.task_dir() / "attempts.jsonl"
        self.assertEqual(journal.read_text(encoding="utf-8"), "{bad\n")
        with self.assertRaises(StateError) as ctx:
            store.attempts(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "corrupt_journal")
        self.assertFalse(
            (self.task_dir() / "lease.lock").exists()
        )

    def task_dir(self):
        return self.store._task_dir(self.scope, "task-1")


if __name__ == "__main__":
    unittest.main()
