import errno
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness import (
    AcceptedOutput,
    AttemptRecord,
    ContractError,
    ExecutionResult,
    ExecutionScope,
    OpOutcome,
    OutputRef,
    StateChanges,
    StateError,
    StateStore,
    StateView,
    TaskLease,
    TaskResult,
    Verdict,
    accept_output,
    canonical_json,
)
from harness.state import _path_exists
from harness.tests.helpers import make_operation, make_task

SCOPE_KEYS = ("run_id", "variant", "block_id")


def accepted_output(task_id, op_id, revision, value):
    candidate = ExecutionResult(
        status="completed", value=value, executor_version="v1"
    )
    verdict = Verdict(
        accepted=True, status="accepted", verifier_version="v1"
    )
    return accept_output(task_id, op_id, revision, candidate, verdict)


def make_record(**overrides):
    fields = dict(
        run_id="r1",
        variant="W",
        block_id="b1",
        task_id="task-1",
        op_id="a",
        attempt=1,
        status="accepted",
        started_ns=100,
        finished_ns=200,
        calls=1,
        route_id="route-1",
        executor_ref="executor.local",
        backend_ref="primary",
        route_reason=None,
        device="cpu",
        executor_version="stub-1",
        error=None,
    )
    fields.update(overrides)
    return AttemptRecord(**fields)


def attempt_json(**overrides):
    data = {
        "run_id": "r1",
        "variant": "W",
        "block_id": "b1",
        "task_id": "task-1",
        "op_id": "a",
        "attempt": 1,
        "status": "accepted",
        "started_ns": 100,
        "finished_ns": 200,
        "duration_ns": 100,
        "calls": 1,
        "route_id": None,
        "executor_ref": None,
        "backend_ref": None,
        "route_reason": None,
        "device": None,
        "executor_version": None,
        "error": None,
    }
    data.update(overrides)
    return canonical_json(data)


def patch_path_method(name, predicate, make_error):
    """Инъекция ошибки в метод Path по имени файла (прочие файлы штатно)."""
    original = getattr(Path, name)

    def replacement(self, *args, **kwargs):
        if predicate(self):
            raise make_error()
        return original(self, *args, **kwargs)

    return mock.patch.object(Path, name, new=replacement)


class StateStoreTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.store = StateStore(self.root)
        self.scope = ExecutionScope("r1", "W", "b1")
        self.task = make_task(
            [make_operation("a"), make_operation("b", depends_on=("a",))]
        )

    def tearDown(self):
        self._tmp.cleanup()

    def task_dir(self, scope=None, task_id="task-1"):
        scope = scope or self.scope
        return self.store._task_dir(scope, task_id)

    def state_path(self, scope=None, task_id="task-1"):
        return self.task_dir(scope, task_id) / "state.json"

    def read_state_text(self, scope=None, task_id="task-1"):
        return self.state_path(scope, task_id).read_text(encoding="utf-8")

    def write_state_text(self, text, scope=None, task_id="task-1"):
        self.state_path(scope, task_id).write_text(text, encoding="utf-8")


class RoundtripAndRevisionTests(StateStoreTestCase):
    def test_create_load_roundtrip(self):
        state = self.store.create(self.scope, self.task)
        self.assertEqual(state.scope, self.scope)
        self.assertEqual(state.task_id, "task-1")
        self.assertEqual(state.revision, 1)
        self.assertEqual(state.status, "running")
        self.assertEqual(state.calls_used, 0)
        self.assertIsNone(state.result)
        self.assertIsNone(state.error)
        self.assertEqual(state.plan, self.task)
        self.assertEqual(
            dict(state.ops),
            {"a": OpOutcome("pending"), "b": OpOutcome("pending")},
        )
        self.assertEqual(dict(state.op_errors), {})
        with self.assertRaises(TypeError):
            state.ops["a"] = OpOutcome("rejected")
        with self.assertRaises(TypeError):
            state.op_errors["a"] = "unavailable"
        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded, state)
        self.assertEqual(self.store.load(self.scope, "task-1"), loaded)

    def test_commit_accepted_output_and_reread(self):
        self.store.create(self.scope, self.task)
        output = accepted_output("task-1", "a", 2, {"x": [1, 2]})
        new_state = self.store.commit(
            self.scope,
            "task-1",
            1,
            StateChanges(
                ops={"a": OpOutcome("accepted", output)}, calls_used=1
            ),
        )
        self.assertEqual(new_state.revision, 2)
        self.assertEqual(new_state.calls_used, 1)
        self.assertEqual(new_state.ops["a"].status, "accepted")
        self.assertEqual(new_state.ops["b"].status, "pending")
        accepted = new_state.ops["a"].output
        self.assertIsInstance(accepted, AcceptedOutput)
        self.assertEqual(accepted.revision, 2)
        self.assertEqual(accepted.task_id, "task-1")
        self.assertEqual(accepted.op_id, "a")
        self.assertEqual(accepted.value, {"x": (1, 2)})
        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded, new_state)
        self.assertEqual(loaded.ops["a"].output.revision, 2)
        self.assertEqual(self.store.load(self.scope, "task-1"), loaded)

    def test_scope_isolation(self):
        scopes = [
            ExecutionScope("r1", "W", "b1"),
            ExecutionScope("r1", "W", "b2"),
            ExecutionScope("r1", "X", "b1"),
            ExecutionScope("r2", "W", "b1"),
        ]
        states = []
        for scope in scopes:
            state = self.store.create(scope, self.task)
            states.append(state)
        for state in states:
            self.assertEqual(state.revision, 1)
        output = accepted_output("task-1", "a", 2, "значение")
        committed = self.store.commit(
            scopes[0],
            "task-1",
            1,
            StateChanges(ops={"a": OpOutcome("accepted", output)}),
        )
        self.assertEqual(committed.revision, 2)
        for scope in scopes[1:]:
            state = self.store.load(scope, "task-1")
            self.assertEqual(state.revision, 1)
            self.assertEqual(state.ops["a"].status, "pending")
            self.assertIsNone(state.ops["a"].output)
        # Каталоги физически разные.
        dirs = {self.task_dir(scope) for scope in scopes}
        self.assertEqual(len(dirs), 4)

    def test_task_exists_and_unknown_task(self):
        self.store.create(self.scope, self.task)
        with self.assertRaises(StateError) as ctx:
            self.store.create(self.scope, self.task)
        self.assertEqual(ctx.exception.code, "task_exists")
        with self.assertRaises(StateError) as ctx:
            self.store.load(self.scope, "missing")
        self.assertEqual(ctx.exception.code, "unknown_task")
        self.assertTrue(
            str(ctx.exception).startswith("state_error code=unknown_task")
        )
        other_scope = ExecutionScope("r1", "W", "b2")
        with self.assertRaises(StateError) as ctx:
            self.store.load(other_scope, "task-1")
        self.assertEqual(ctx.exception.code, "unknown_task")
        # Создание в другой области не конфликтует.
        self.store.create(other_scope, self.task)
        with self.assertRaises(StateError) as ctx:
            self.store.view(self.scope, "missing")
        self.assertEqual(ctx.exception.code, "unknown_task")

    def test_create_does_not_run_static_planner(self):
        task = make_task(
            [
                make_operation("a", depends_on=("b",)),
                make_operation("b"),
            ]
        )
        state = self.store.create(self.scope, task)
        self.assertEqual(state.plan, task)
        self.assertEqual(self.store.load(self.scope, "task-1"), state)

    def test_revision_conflict(self):
        self.store.create(self.scope, self.task)
        with self.assertRaises(StateError) as ctx:
            self.store.commit(
                self.scope, "task-1", 2, StateChanges(calls_used=1)
            )
        self.assertEqual(ctx.exception.code, "revision_conflict")
        self.assertEqual(self.store.load(self.scope, "task-1").revision, 1)
        self.store.commit(self.scope, "task-1", 1, StateChanges(calls_used=1))
        with self.assertRaises(StateError) as ctx:
            self.store.commit(
                self.scope, "task-1", 1, StateChanges(calls_used=2)
            )
        self.assertEqual(ctx.exception.code, "revision_conflict")
        with self.assertRaises(StateError) as ctx:
            self.store.commit(
                self.scope, "task-1", True, StateChanges(calls_used=2)
            )
        self.assertEqual(ctx.exception.code, "revision_conflict")
        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.revision, 2)
        self.assertEqual(loaded.calls_used, 1)

    def test_view_reports_current_revision(self):
        self.store.create(self.scope, self.task)
        self.assertEqual(
            self.store.view(self.scope, "task-1"),
            StateView(task_id="task-1", revision=1),
        )
        self.store.commit(self.scope, "task-1", 1, StateChanges(calls_used=1))
        self.assertEqual(
            self.store.view(self.scope, "task-1"),
            StateView(task_id="task-1", revision=2),
        )


class LeaseTests(StateStoreTestCase):
    def test_lease_exclusion_and_release(self):
        self.store.create(self.scope, self.task)
        lease = self.store.lease(self.scope, "task-1")
        lock_path = self.task_dir() / "lease.lock"
        self.assertTrue(lock_path.exists())
        lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
        self.assertEqual(lock_data["token"], lease.token)
        self.assertEqual(lock_data["pid"], os.getpid())
        self.assertIsInstance(lock_data["created_ns"], int)
        with self.assertRaises(StateError) as ctx:
            self.store.lease(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "lease_held")
        lease.release()
        self.assertFalse(lock_path.exists())
        lease.release()
        with self.store.lease(self.scope, "task-1") as second:
            self.assertIsInstance(second.state(), type(second.state()))
            self.assertEqual(second.state().revision, 1)
        self.assertFalse(lock_path.exists())

    def test_context_manager_releases_on_exception(self):
        self.store.create(self.scope, self.task)
        with self.assertRaises(RuntimeError):
            with self.store.lease(self.scope, "task-1"):
                raise RuntimeError("boom")
        lock_path = self.task_dir() / "lease.lock"
        self.assertFalse(lock_path.exists())
        with self.store.lease(self.scope, "task-1") as lease:
            self.assertEqual(lease.state().revision, 1)
        self.assertFalse(lock_path.exists())

    def test_lease_unknown_task(self):
        with self.assertRaises(StateError) as ctx:
            self.store.lease(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "unknown_task")

    def test_foreign_lock_is_not_stolen(self):
        self.store.create(self.scope, self.task)
        lock_path = self.task_dir() / "lease.lock"
        # Протухший lock после краха снимается только явно.
        lock_path.write_text(
            canonical_json({"token": "foreign", "pid": 1, "created_ns": 0}),
            encoding="utf-8",
        )
        with self.assertRaises(StateError) as ctx:
            self.store.lease(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "lease_held")
        self.assertTrue(lock_path.exists())
        lock_path.unlink()
        lease = self.store.lease(self.scope, "task-1")
        # Подмена токена не даёт удалить чужой lock при release.
        lock_path.write_text(
            canonical_json({"token": "other", "pid": 2, "created_ns": 0}),
            encoding="utf-8",
        )
        lease.release()
        self.assertTrue(lock_path.exists())
        lock_path.unlink()

    def test_store_commit_wraps_lease(self):
        self.store.create(self.scope, self.task)
        state = self.store.commit(
            self.scope, "task-1", 1, StateChanges(calls_used=2)
        )
        self.assertEqual(state.revision, 2)
        self.assertFalse((self.task_dir() / "lease.lock").exists())
        self.assertEqual(
            sorted(path.name for path in self.task_dir().iterdir()),
            ["state.json"],
        )

    def test_commit_after_release_is_lease_lost(self):
        self.store.create(self.scope, self.task)
        before = self.read_state_text()
        lease = self.store.lease(self.scope, "task-1")
        lease.release()
        with self.assertRaises(StateError) as ctx:
            lease.commit(1, StateChanges(calls_used=1))
        self.assertEqual(ctx.exception.code, "lease_lost")
        self.assertEqual(self.read_state_text(), before)
        with self.assertRaises(StateError) as ctx:
            lease.record_attempt(make_record())
        self.assertEqual(ctx.exception.code, "lease_lost")
        self.assertEqual(self.store.attempts(self.scope, "task-1"), ())

    def test_stale_lease_cannot_commit_after_handover(self):
        self.store.create(self.scope, self.task)
        before = self.read_state_text()
        first = self.store.lease(self.scope, "task-1")
        first.release()
        second = self.store.lease(self.scope, "task-1")
        try:
            with self.assertRaises(StateError) as ctx:
                first.commit(1, StateChanges(calls_used=1))
            self.assertEqual(ctx.exception.code, "lease_lost")
            self.assertEqual(self.read_state_text(), before)
            self.assertEqual(
                self.store.load(self.scope, "task-1").revision, 1
            )
            state = second.commit(1, StateChanges(calls_used=1))
            self.assertEqual(state.revision, 2)
        finally:
            second.release()

    def test_commit_requires_matching_lock_token(self):
        self.store.create(self.scope, self.task)
        before = self.read_state_text()
        lease = self.store.lease(self.scope, "task-1")
        lock_path = self.task_dir() / "lease.lock"
        lock_path.write_text(
            canonical_json(
                {"token": "other", "pid": 2, "created_ns": 0}
            ),
            encoding="utf-8",
        )
        try:
            with self.assertRaises(StateError) as ctx:
                lease.commit(1, StateChanges(calls_used=1))
            self.assertEqual(ctx.exception.code, "lease_lost")
            self.assertEqual(self.read_state_text(), before)
            lock_path.unlink()
            with self.assertRaises(StateError) as ctx:
                lease.commit(1, StateChanges(calls_used=1))
            self.assertEqual(ctx.exception.code, "lease_lost")
            self.assertEqual(self.read_state_text(), before)
        finally:
            if lock_path.exists():
                lock_path.unlink()
            lease.release()

    def test_record_attempt_while_lease_held_by_another(self):
        self.store.create(self.scope, self.task)
        lease = self.store.lease(self.scope, "task-1")
        try:
            with self.assertRaises(StateError) as ctx:
                self.store.record_attempt(self.scope, make_record())
            self.assertEqual(ctx.exception.code, "lease_held")
            self.assertEqual(self.store.attempts(self.scope, "task-1"), ())
            record = make_record()
            lease.record_attempt(record)
            self.assertEqual(
                self.store.attempts(self.scope, "task-1"), (record,)
            )
        finally:
            lease.release()


class LockOwnershipReadErrorTests(StateStoreTestCase):
    """Чтение lock в проверке владения: утрата владения ≠ сбой чтения."""

    def setUp(self):
        super().setUp()
        self.store.create(self.scope, self.task)
        self.lock_path = self.task_dir() / "lease.lock"
        self.journal_path = self.task_dir() / "attempts.jsonl"

    def lease_patch(self, errno_value):
        return patch_path_method(
            "read_text",
            lambda path: path.name == "lease.lock",
            lambda: OSError(errno_value, "lock read"),
        )

    def test_lock_read_eio_is_io_error_not_lease_lost(self):
        before = self.read_state_text()
        lease = self.store.lease(self.scope, "task-1")
        with self.lease_patch(errno.EIO):
            with self.assertRaises(StateError) as ctx:
                lease.commit(1, StateChanges(calls_used=1))
            self.assertEqual(ctx.exception.code, "io_error")
            self.assertEqual(self.read_state_text(), before)
            self.assertEqual(lease.state().revision, 1)
            self.assertEqual(
                sorted(path.name for path in self.task_dir().iterdir()),
                ["lease.lock", "state.json"],
            )
            with self.assertRaises(StateError) as ctx:
                lease.record_attempt(make_record())
            self.assertEqual(ctx.exception.code, "io_error")
            self.assertFalse(self.journal_path.exists())
            self.assertEqual(self.read_state_text(), before)
        lease.release()
        self.assertFalse(self.lock_path.exists())

    def test_lock_read_enametoolong_is_invalid_path(self):
        before = self.read_state_text()
        lease = self.store.lease(self.scope, "task-1")
        with self.lease_patch(errno.ENAMETOOLONG):
            with self.assertRaises(StateError) as ctx:
                lease.commit(1, StateChanges(calls_used=1))
            self.assertEqual(ctx.exception.code, "invalid_path")
            self.assertEqual(self.read_state_text(), before)
            with self.assertRaises(StateError) as ctx:
                lease.record_attempt(make_record())
            self.assertEqual(ctx.exception.code, "invalid_path")
            self.assertFalse(self.journal_path.exists())
            self.assertEqual(self.read_state_text(), before)
        lease.release()
        self.assertFalse(self.lock_path.exists())

    def test_missing_lock_is_lease_lost(self):
        before = self.read_state_text()
        lease = self.store.lease(self.scope, "task-1")
        self.lock_path.unlink()
        with self.assertRaises(StateError) as ctx:
            lease.commit(1, StateChanges(calls_used=1))
        self.assertEqual(ctx.exception.code, "lease_lost")
        self.assertEqual(self.read_state_text(), before)
        with self.assertRaises(StateError) as ctx:
            lease.record_attempt(make_record())
        self.assertEqual(ctx.exception.code, "lease_lost")
        self.assertFalse(self.journal_path.exists())
        self.assertEqual(self.read_state_text(), before)
        lease.release()
        self.assertFalse(self.lock_path.exists())

    def test_bad_lock_content_is_lease_lost(self):
        lease = self.store.lease(self.scope, "task-1")
        before = self.read_state_text()
        bad_contents = [
            "{not json",
            "[]",
            canonical_json({"pid": 2, "created_ns": 0}),
            canonical_json({"token": "other", "pid": 2, "created_ns": 0}),
        ]
        try:
            for content in bad_contents:
                with self.subTest(content=content):
                    self.lock_path.write_text(content, encoding="utf-8")
                    with self.assertRaises(StateError) as ctx:
                        lease.commit(1, StateChanges(calls_used=1))
                    self.assertEqual(ctx.exception.code, "lease_lost")
                    self.assertEqual(self.read_state_text(), before)
                    with self.assertRaises(StateError) as ctx:
                        lease.record_attempt(make_record())
                    self.assertEqual(ctx.exception.code, "lease_lost")
                    self.assertFalse(self.journal_path.exists())
        finally:
            self.lock_path.unlink(missing_ok=True)
            lease.release()

    def test_lock_read_enotdir_is_lease_lost(self):
        before = self.read_state_text()
        lease = self.store.lease(self.scope, "task-1")
        with self.lease_patch(errno.ENOTDIR):
            for call in (
                lambda: lease.commit(1, StateChanges(calls_used=1)),
                lambda: lease.record_attempt(make_record()),
            ):
                with self.assertRaises(StateError) as ctx:
                    call()
                self.assertEqual(ctx.exception.code, "lease_lost")
        self.assertEqual(self.read_state_text(), before)
        self.assertFalse(self.journal_path.exists())
        lease.release()
        self.assertFalse(self.lock_path.exists())

    def test_injection_removed_before_release_cleans_lock(self):
        lease = self.store.lease(self.scope, "task-1")
        with self.lease_patch(errno.EIO):
            with self.assertRaises(StateError) as ctx:
                lease.commit(1, StateChanges(calls_used=1))
            self.assertEqual(ctx.exception.code, "io_error")
            self.assertTrue(self.lock_path.exists())
        self.assertTrue(self.lock_path.exists())
        lease.release()
        self.assertFalse(self.lock_path.exists())
        self.assertEqual(
            sorted(path.name for path in self.task_dir().iterdir()),
            ["state.json"],
        )


class StrictLockDecoderTests(StateStoreTestCase):
    """Строгий разбор lock: повреждение — lease_lost, не сырой RecursionError."""

    def setUp(self):
        super().setUp()
        self.store.create(self.scope, self.task)
        self.lock_path = self.task_dir() / "lease.lock"
        self.journal_path = self.task_dir() / "attempts.jsonl"

    def assert_lock_lease_lost(self, content_bytes):
        before = self.read_state_text()
        lease = self.store.lease(self.scope, "task-1")
        try:
            self.lock_path.write_bytes(content_bytes)
            for call in (
                lambda: lease.commit(1, StateChanges(calls_used=1)),
                lambda: lease.record_attempt(make_record()),
            ):
                with self.assertRaises(StateError) as ctx:
                    call()
                self.assertEqual(ctx.exception.code, "lease_lost")
            self.assertEqual(self.read_state_text(), before)
            self.assertFalse(self.journal_path.exists())
            loaded = self.store.load(self.scope, "task-1")
            self.assertEqual(loaded.revision, 1)
            self.assertEqual(loaded.ops["a"].status, "pending")
        finally:
            self.lock_path.unlink(missing_ok=True)
            lease.release()

    def test_deep_nesting_is_lease_lost_not_recursion_error(self):
        self.assert_lock_lease_lost(b"[" * 2000)

    def test_nan_token_is_lease_lost(self):
        self.assert_lock_lease_lost(b'{"token": NaN}')

    def test_duplicate_token_key_is_lease_lost(self):
        # Дубль ключа token отклоняется, даже если оба значения равны
        # собственному токену lease (обычный json.loads взял бы последний).
        before = self.read_state_text()
        lease = self.store.lease(self.scope, "task-1")
        try:
            self.lock_path.write_text(
                '{"token": "%s", "token": "%s"}'
                % (lease.token, lease.token),
                encoding="utf-8",
            )
            for call in (
                lambda: lease.commit(1, StateChanges(calls_used=1)),
                lambda: lease.record_attempt(make_record()),
            ):
                with self.assertRaises(StateError) as ctx:
                    call()
                self.assertEqual(ctx.exception.code, "lease_lost")
            self.assertEqual(self.read_state_text(), before)
            self.assertFalse(self.journal_path.exists())
        finally:
            self.lock_path.unlink(missing_ok=True)
            lease.release()

    def test_non_utf8_lock_is_lease_lost(self):
        self.assert_lock_lease_lost(b"\xff\xfe\x00not utf-8")


class ReleaseBestEffortTests(StateStoreTestCase):
    """release не маскирует первичное исключение тела with."""

    def setUp(self):
        super().setUp()
        self.store.create(self.scope, self.task)
        self.lock_path = self.task_dir() / "lease.lock"

    def test_primary_exception_not_masked_by_corrupt_lock_release(self):
        class PrimaryError(Exception):
            pass

        with self.assertRaises(PrimaryError) as ctx:
            with self.store.lease(self.scope, "task-1") as lease:
                self.lock_path.write_text("[" * 2000, encoding="utf-8")
                raise PrimaryError("primary")
        self.assertIsInstance(ctx.exception, PrimaryError)
        # release не смог разобрать lock: файл остался для offline cleanup.
        self.assertTrue(self.lock_path.exists())
        self.lock_path.unlink()

    def test_primary_exception_not_masked_by_unexpected_release_error(self):
        with mock.patch(
            "harness.state._read_lock_token",
            side_effect=RuntimeError("release boom"),
        ):
            with self.assertRaises(KeyError) as ctx:
                with self.store.lease(self.scope, "task-1") as lease:
                    raise KeyError("primary")
        self.assertEqual(ctx.exception.args, ("primary",))
        self.assertTrue(self.lock_path.exists())
        self.lock_path.unlink()

    def test_release_with_corrupt_lock_is_silent(self):
        lease = self.store.lease(self.scope, "task-1")
        self.lock_path.write_text("[" * 2000, encoding="utf-8")
        lease.release()
        self.assertTrue(self.lock_path.exists())
        self.lock_path.unlink()

    def lease_read_eio_patch(self):
        return patch_path_method(
            "read_text",
            lambda path: path.name == "lease.lock",
            lambda: OSError(errno.EIO, "lock read"),
        )

    def test_release_lock_read_eio_is_silent_leaves_lock_and_next_held(
        self,
    ):
        lease = self.store.lease(self.scope, "task-1")
        with self.lease_read_eio_patch():
            lease.release()
        # release best-effort: не бросил, остаточный lock для offline cleanup.
        self.assertTrue(self.lock_path.exists())
        with self.assertRaises(StateError) as ctx:
            self.store.lease(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "lease_held")
        # Явный offline cleanup возвращает возможность захвата.
        self.lock_path.unlink()
        with self.store.lease(self.scope, "task-1") as second:
            self.assertEqual(second.state().revision, 1)
        self.assertFalse(self.lock_path.exists())

    def test_primary_exception_not_masked_by_lock_read_eio_release(self):
        class PrimaryError(Exception):
            pass

        lease = self.store.lease(self.scope, "task-1")
        with self.assertRaises(PrimaryError) as ctx:
            with self.lease_read_eio_patch():
                with lease:
                    raise PrimaryError("primary")
        self.assertIsInstance(ctx.exception, PrimaryError)
        self.assertEqual(ctx.exception.args, ("primary",))
        self.assertTrue(self.lock_path.exists())
        self.lock_path.unlink()


class AtomicCreateTests(StateStoreTestCase):
    def test_repeated_create_task_exists_only_from_link(self):
        self.store.create(self.scope, self.task)
        before = self.read_state_text()
        real_link = os.link
        seen = {}

        def link_spy(src, dst):
            seen["called"] = seen.get("called", 0) + 1
            seen["src"] = src
            seen["dst"] = dst
            seen["tmp_existed"] = Path(src).exists()
            return real_link(src, dst)

        with mock.patch(
            "harness.state.os.link", side_effect=link_spy
        ):
            with self.assertRaises(StateError) as ctx:
                self.store.create(self.scope, self.task)
        self.assertEqual(ctx.exception.code, "task_exists")
        # Источник task_exists — конфликт os.link с state.json.
        self.assertEqual(seen["called"], 1)
        self.assertEqual(seen["dst"], str(self.state_path()))
        self.assertTrue(seen["tmp_existed"])
        self.assertTrue(seen["src"].endswith(".tmp"))
        # Снимок не перезаписан, temp убран после отказа link.
        self.assertEqual(self.read_state_text(), before)
        self.assertEqual(
            sorted(path.name for path in self.task_dir().iterdir()),
            ["state.json"],
        )

    def test_create_does_not_probe_exists_before_link(self):
        # Ранний stat-пробы task_exists в create нет: единственный источник —
        # FileExistsError от os.link.
        with mock.patch(
            "harness.state._path_exists",
            side_effect=AssertionError("create must not stat-probe exists"),
        ):
            state = self.store.create(self.scope, self.task)
        self.assertEqual(state.revision, 1)
        self.assertTrue(self.state_path().exists())

    def test_create_race_competitor_after_exists_check(self):
        competitor = canonical_json({"competitor": "original"})

        class CompetingStore(StateStore):
            def _atomic_create_text(self, path, text):
                path.write_text(competitor, encoding="utf-8")
                return super()._atomic_create_text(path, text)

        store = CompetingStore(self.root)
        scope = ExecutionScope("r1", "W", "race-block")
        task = make_task([make_operation("a")], task_id="race-task")
        with self.assertRaises(StateError) as ctx:
            store.create(scope, task)
        self.assertEqual(ctx.exception.code, "task_exists")
        state_path = store._state_path(scope, "race-task")
        # Содержимое конкурента не перезаписано, временных файлов нет.
        self.assertEqual(state_path.read_text(encoding="utf-8"), competitor)
        self.assertEqual(
            sorted(path.name for path in state_path.parent.iterdir()),
            ["state.json"],
        )

    def test_repeated_create_after_commit_does_not_overwrite(self):
        self.store.create(self.scope, self.task)
        self.store.commit(
            self.scope, "task-1", 1, StateChanges(calls_used=1)
        )
        before = self.read_state_text()
        with self.assertRaises(StateError) as ctx:
            self.store.create(self.scope, self.task)
        self.assertEqual(ctx.exception.code, "task_exists")
        self.assertEqual(self.read_state_text(), before)
        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.revision, 2)
        self.assertEqual(loaded.calls_used, 1)
        self.assertEqual(
            sorted(path.name for path in self.task_dir().iterdir()),
            ["state.json"],
        )


class TempNameCollisionTests(StateStoreTestCase):
    """Коллизия временного имени: io_error, чужой temp не трогаем."""

    def setUp(self):
        super().setUp()
        self.task_dir().mkdir(parents=True, exist_ok=True)
        self.foreign_tmp = self.task_dir() / ".state.json.fixed0.tmp"

    def patch_uuid(self):
        return mock.patch(
            "harness.state.uuid.uuid4",
            return_value=mock.Mock(hex="fixed0"),
        )

    def assert_foreign_intact(self):
        self.assertTrue(self.foreign_tmp.exists())
        self.assertEqual(
            self.foreign_tmp.read_text(encoding="utf-8"), "foreign"
        )

    def test_create_temp_collision_is_io_error_not_task_exists(self):
        self.foreign_tmp.write_text("foreign", encoding="utf-8")
        with self.patch_uuid():
            with self.assertRaises(StateError) as ctx:
                self.store.create(self.scope, self.task)
        self.assertEqual(ctx.exception.code, "io_error")
        self.assertFalse(self.state_path().exists())
        self.assert_foreign_intact()
        self.assertEqual(
            sorted(path.name for path in self.task_dir().iterdir()),
            [".state.json.fixed0.tmp"],
        )

    def test_commit_temp_collision_is_io_error_foreign_temp_intact(self):
        self.store.create(self.scope, self.task)
        before = self.read_state_text()
        self.foreign_tmp.write_text("foreign", encoding="utf-8")
        with self.store.lease(self.scope, "task-1") as lease:
            with self.patch_uuid():
                with self.assertRaises(StateError) as ctx:
                    lease.commit(1, StateChanges(calls_used=1))
            self.assertEqual(ctx.exception.code, "io_error")
            self.assertEqual(self.read_state_text(), before)
            self.assertEqual(lease.state().revision, 1)
            self.assert_foreign_intact()
            self.assertEqual(
                sorted(path.name for path in self.task_dir().iterdir()),
                [".state.json.fixed0.tmp", "lease.lock", "state.json"],
            )
        self.assert_foreign_intact()
        self.assertEqual(
            sorted(path.name for path in self.task_dir().iterdir()),
            [".state.json.fixed0.tmp", "state.json"],
        )


class CreateStructuralCompatibilityTests(StateStoreTestCase):
    def test_create_rejects_schema_version_mismatch_without_file(self):
        task = make_task(
            [make_operation("a")], schema_version=2
        )
        with self.assertRaises(ContractError) as ctx:
            self.store.create(self.scope, task)
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "task")
        self.assertFalse(self.state_path().exists())
        self.assertFalse(self.task_dir().exists())

    def test_create_rejects_bad_input_types_without_file(self):
        task = make_task(
            [make_operation("a", input_types={"x": 1})]
        )
        with self.assertRaises(ContractError) as ctx:
            self.store.create(self.scope, task)
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "task")
        self.assertFalse(self.state_path().exists())
        self.assertFalse(self.task_dir().exists())

    def test_valid_plan_passes_roundtrip_and_load(self):
        task = make_task(
            [
                make_operation(
                    "a",
                    inputs={"x": 1},
                    input_types={"x": "integer"},
                )
            ]
        )
        state = self.store.create(self.scope, task)
        self.assertEqual(self.store.load(self.scope, "task-1"), state)
        self.assertEqual(
            state.plan.operations[0].input_types, {"x": "integer"}
        )

    @unittest.skipUnless(
        hasattr(sys, "get_int_max_str_digits")
        and 0 < sys.get_int_max_str_digits() < 4501,
        "глобальный лимит Python на длину int-строки недоступен или отключён",
    )
    def test_create_large_int_metadata_is_serialization_failed(self):
        task = make_task(
            [make_operation("a")], metadata={"n": 10**4500}
        )
        with self.assertRaises(ContractError) as ctx:
            self.store.create(self.scope, task)
        self.assertEqual(ctx.exception.code, "serialization_failed")
        self.assertFalse(self.state_path().exists())
        self.assertFalse(self.task_dir().exists())

    def test_create_serialization_error_propagates_as_serialization_failed(
        self,
    ):
        task = make_task([make_operation("a")])
        with mock.patch(
            "harness.contracts.json.dumps", side_effect=ValueError
        ):
            with self.assertRaises(ContractError) as ctx:
                self.store.create(self.scope, task)
        self.assertEqual(ctx.exception.code, "serialization_failed")
        self.assertFalse(self.state_path().exists())
        self.assertFalse(self.task_dir().exists())


class ChangeValidationTests(StateStoreTestCase):
    def test_terminal_status_is_immutable(self):
        self.store.create(self.scope, self.task)
        self.store.commit(
            self.scope,
            "task-1",
            1,
            StateChanges(ops={"a": OpOutcome("rejected")}),
        )
        before = self.read_state_text()
        with self.assertRaises(StateError) as ctx:
            self.store.commit(
                self.scope,
                "task-1",
                2,
                StateChanges(ops={"a": OpOutcome("failed")}),
            )
        self.assertEqual(ctx.exception.code, "invalid_transition")
        self.assertEqual(self.read_state_text(), before)
        self.assertEqual(self.store.load(self.scope, "task-1").revision, 2)

    def test_repeat_finish_rejected(self):
        self.store.create(self.scope, self.task)
        result = TaskResult(
            task_id="task-1",
            status="skipped",
            source=OutputRef("b", ""),
            revision=None,
            value=None,
            error="source_skipped",
        )
        finished = self.store.commit(
            self.scope,
            "task-1",
            1,
            StateChanges(
                ops={
                    "a": OpOutcome("rejected"),
                    "b": OpOutcome("skipped"),
                },
                finish=result,
            ),
        )
        self.assertEqual(finished.status, "finished")
        self.assertEqual(finished.result, result)
        self.assertEqual(finished.revision, 2)
        before = self.read_state_text()
        with self.assertRaises(StateError) as ctx:
            self.store.commit(
                self.scope, "task-1", 2, StateChanges(finish=result)
            )
        self.assertEqual(ctx.exception.code, "already_finished")
        self.assertEqual(self.read_state_text(), before)

    def test_ops_change_validation(self):
        self.store.create(self.scope, self.task)
        before = self.read_state_text()

        # accepted с ревизией != expected + 1
        bad_revision = accepted_output("task-1", "a", 1, None)
        with self.assertRaises(StateError) as ctx:
            self.store.commit(
                self.scope,
                "task-1",
                1,
                StateChanges(ops={"a": OpOutcome("accepted", bad_revision)}),
            )
        self.assertEqual(ctx.exception.code, "invalid_changes")

        # accepted с чужим task_id / op_id
        wrong_task = accepted_output("task-2", "a", 2, None)
        with self.assertRaises(StateError) as ctx:
            self.store.commit(
                self.scope,
                "task-1",
                1,
                StateChanges(ops={"a": OpOutcome("accepted", wrong_task)}),
            )
        self.assertEqual(ctx.exception.code, "invalid_changes")
        wrong_op = accepted_output("task-1", "b", 2, None)
        with self.assertRaises(StateError) as ctx:
            self.store.commit(
                self.scope,
                "task-1",
                1,
                StateChanges(ops={"a": OpOutcome("accepted", wrong_op)}),
            )
        self.assertEqual(ctx.exception.code, "invalid_changes")

        # Неизвестный ключ вне плана
        with self.assertRaises(StateError) as ctx:
            self.store.commit(
                self.scope,
                "task-1",
                1,
                StateChanges(ops={"zzz": OpOutcome("rejected")}),
            )
        self.assertEqual(ctx.exception.code, "invalid_changes")

        # accepted без output / не-accepted с output — на уровне changes
        no_output = OpOutcome("rejected")
        object.__setattr__(no_output, "status", "accepted")
        object.__setattr__(no_output, "output", None)
        with self.assertRaises(StateError) as ctx:
            self.store.commit(
                self.scope,
                "task-1",
                1,
                StateChanges(ops={"a": no_output}),
            )
        self.assertEqual(ctx.exception.code, "invalid_changes")
        stray_output = OpOutcome(
            "accepted", AcceptedOutput("task-1", "a", 2, None)
        )
        object.__setattr__(stray_output, "status", "rejected")
        with self.assertRaises(StateError) as ctx:
            self.store.commit(
                self.scope,
                "task-1",
                1,
                StateChanges(ops={"a": stray_output}),
            )
        self.assertEqual(ctx.exception.code, "invalid_changes")

        # Новый статус pending не терминален
        with self.assertRaises(StateError) as ctx:
            self.store.commit(
                self.scope,
                "task-1",
                1,
                StateChanges(ops={"a": OpOutcome("pending")}),
            )
        self.assertEqual(ctx.exception.code, "invalid_changes")

        self.assertEqual(self.read_state_text(), before)
        self.assertEqual(self.store.load(self.scope, "task-1").revision, 1)

    def test_calls_used_and_finish_validation(self):
        self.store.create(self.scope, self.task)
        state = self.store.commit(
            self.scope, "task-1", 1, StateChanges(calls_used=5)
        )
        self.assertEqual(state.calls_used, 5)
        before = self.read_state_text()
        with self.assertRaises(StateError) as ctx:
            self.store.commit(
                self.scope, "task-1", 2, StateChanges(calls_used=4)
            )
        self.assertEqual(ctx.exception.code, "invalid_changes")
        bad_calls = StateChanges()
        object.__setattr__(bad_calls, "calls_used", True)
        with self.assertRaises(StateError) as ctx:
            self.store.commit(self.scope, "task-1", 2, bad_calls)
        self.assertEqual(ctx.exception.code, "invalid_changes")

        # finish с pending → invalid_changes
        result = TaskResult(
            task_id="task-1",
            status="ready",
            source=OutputRef("b", ""),
            revision=None,
            value=None,
        )
        with self.assertRaises(StateError) as ctx:
            self.store.commit(
                self.scope, "task-1", 2, StateChanges(finish=result)
            )
        self.assertEqual(ctx.exception.code, "invalid_changes")

        # finish с чужим task_id → invalid_changes
        wrong_result = TaskResult(
            task_id="task-2",
            status="ready",
            source=OutputRef("b", ""),
            revision=None,
            value=None,
        )
        with self.assertRaises(StateError) as ctx:
            self.store.commit(
                self.scope,
                "task-1",
                2,
                StateChanges(
                    ops={
                        "a": OpOutcome("rejected"),
                        "b": OpOutcome("skipped"),
                    },
                    finish=wrong_result,
                ),
            )
        self.assertEqual(ctx.exception.code, "invalid_changes")
        self.assertEqual(self.read_state_text(), before)

        # error уровня прогона должен быть точным str
        bad_error = StateChanges(error="ok")
        object.__setattr__(bad_error, "error", 5)
        with self.assertRaises(StateError) as ctx:
            self.store.commit(self.scope, "task-1", 2, bad_error)
        self.assertEqual(ctx.exception.code, "invalid_changes")

        # finish применяется после ops: обе операции терминальны в том же commit
        output = accepted_output("task-1", "a", 3, {"ok": True})
        ready = TaskResult(
            task_id="task-1",
            status="ready",
            source=OutputRef("b", ""),
            revision=3,
            value={"ok": True},
        )
        finished = self.store.commit(
            self.scope,
            "task-1",
            2,
            StateChanges(
                ops={
                    "a": OpOutcome("accepted", output),
                    "b": OpOutcome("accepted", accepted_output(
                        "task-1", "b", 3, {"ok": True}
                    )),
                },
                calls_used=5,
                finish=ready,
                error="run_note",
            ),
        )
        self.assertEqual(finished.revision, 3)
        self.assertEqual(finished.status, "finished")
        self.assertEqual(finished.result, ready)
        self.assertEqual(finished.error, "run_note")
        self.assertEqual(self.store.load(self.scope, "task-1"), finished)


class FinishCanonicalTests(StateStoreTestCase):
    def finish_state(self, ops, finish):
        self.store.create(self.scope, self.task)
        before = self.read_state_text()
        with self.assertRaises(StateError) as ctx:
            self.store.commit(
                self.scope,
                "task-1",
                1,
                StateChanges(ops=ops, finish=finish),
            )
        self.assertEqual(ctx.exception.code, "invalid_changes")
        self.assertEqual(ctx.exception.detail, "finish")
        self.assertEqual(self.read_state_text(), before)
        self.assertEqual(self.store.load(self.scope, "task-1").revision, 1)

    def test_correct_projection_passes(self):
        self.store.create(self.scope, self.task)
        output_a = accepted_output("task-1", "a", 2, "a-value")
        output_b = accepted_output("task-1", "b", 2, "b-value")
        finish = TaskResult(
            task_id="task-1",
            status="ready",
            source=OutputRef("b", ""),
            revision=2,
            value="b-value",
        )
        state = self.store.commit(
            self.scope,
            "task-1",
            1,
            StateChanges(
                ops={
                    "a": OpOutcome("accepted", output_a),
                    "b": OpOutcome("accepted", output_b),
                },
                finish=finish,
            ),
        )
        self.assertEqual(state.status, "finished")
        self.assertEqual(state.result, finish)

    def test_false_ready_with_non_accepted_source_rejected(self):
        finish = TaskResult(
            task_id="task-1",
            status="ready",
            source=OutputRef("b", ""),
            revision=None,
            value=None,
        )
        self.finish_state(
            {"a": OpOutcome("rejected"), "b": OpOutcome("skipped")},
            finish,
        )

    def test_wrong_source_rejected(self):
        output_a = accepted_output("task-1", "a", 2, "a-value")
        output_b = accepted_output("task-1", "b", 2, "b-value")
        finish = TaskResult(
            task_id="task-1",
            status="ready",
            source=OutputRef("a", ""),
            revision=2,
            value="a-value",
        )
        self.finish_state(
            {
                "a": OpOutcome("accepted", output_a),
                "b": OpOutcome("accepted", output_b),
            },
            finish,
        )

    def test_wrong_revision_rejected(self):
        output_a = accepted_output("task-1", "a", 2, "a-value")
        output_b = accepted_output("task-1", "b", 2, "b-value")
        finish = TaskResult(
            task_id="task-1",
            status="ready",
            source=OutputRef("b", ""),
            revision=1,
            value="b-value",
        )
        self.finish_state(
            {
                "a": OpOutcome("accepted", output_a),
                "b": OpOutcome("accepted", output_b),
            },
            finish,
        )

    def test_wrong_value_rejected(self):
        output_a = accepted_output("task-1", "a", 2, "a-value")
        output_b = accepted_output("task-1", "b", 2, "b-value")
        finish = TaskResult(
            task_id="task-1",
            status="ready",
            source=OutputRef("b", ""),
            revision=2,
            value="other",
        )
        self.finish_state(
            {
                "a": OpOutcome("accepted", output_a),
                "b": OpOutcome("accepted", output_b),
            },
            finish,
        )

    def test_wrong_status_and_error_rejected(self):
        finish = TaskResult(
            task_id="task-1",
            status="failed",
            source=OutputRef("b", ""),
            revision=None,
            value=None,
            error="source_skipped",
        )
        self.finish_state(
            {"a": OpOutcome("rejected"), "b": OpOutcome("skipped")},
            finish,
        )

    def test_python_equal_but_noncanonical_finish_rejected(self):
        # Python-равенство True == 1 == 1.0 не делает проекцию каноничной.
        cases = (
            ("bool_vs_int", {"ok": True}, {"ok": 1}),
            ("int_vs_float", 1, 1.0),
            (
                "nested_structures",
                {"a": [{"ok": True}, 1]},
                {"a": [{"ok": 1}, 1.0]},
            ),
        )
        for name, expected_value, finish_value in cases:
            with self.subTest(case=name):
                path = self.state_path()
                if path.exists():
                    path.unlink()
                ops = {
                    "a": OpOutcome(
                        "accepted",
                        accepted_output("task-1", "a", 2, "a-value"),
                    ),
                    "b": OpOutcome(
                        "accepted",
                        accepted_output(
                            "task-1", "b", 2, expected_value
                        ),
                    ),
                }
                finish = TaskResult(
                    task_id="task-1",
                    status="ready",
                    source=OutputRef("b", ""),
                    revision=2,
                    value=finish_value,
                )
                self.assertEqual(finish.value, ops["b"].output.value)
                self.finish_state(ops, finish)

    def test_correct_projection_stored_with_exact_types(self):
        self.store.create(self.scope, self.task)
        output_a = accepted_output("task-1", "a", 2, "a-value")
        value_b = {
            "ok": True,
            "n": 1,
            "f": 1.5,
            "nested": [None, False, {"s": "x"}],
        }
        output_b = accepted_output("task-1", "b", 2, value_b)
        finish = TaskResult(
            task_id="task-1",
            status="ready",
            source=OutputRef("b", ""),
            revision=2,
            value=value_b,
        )
        state = self.store.commit(
            self.scope,
            "task-1",
            1,
            StateChanges(
                ops={
                    "a": OpOutcome("accepted", output_a),
                    "b": OpOutcome("accepted", output_b),
                },
                finish=finish,
            ),
        )
        self.assertEqual(state.status, "finished")
        self.assertEqual(state.result, finish)
        # Сохраняется вычисленная проекция, а не переданный объект.
        self.assertIsNot(state.result, finish)
        data = json.loads(self.read_state_text())
        result_value = data["result"]["value"]
        self.assertIs(result_value["ok"], True)
        self.assertIs(type(result_value["n"]), int)
        self.assertIs(type(result_value["f"]), float)
        self.assertEqual(
            result_value["nested"], [None, False, {"s": "x"}]
        )
        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.result, state.result)
        self.assertIs(loaded.result.value["ok"], True)
        self.assertIs(type(loaded.result.value["n"]), int)
        self.assertIs(type(loaded.result.value["f"]), float)

    def test_forged_finished_result_json_type_is_corrupt(self):
        self.store.create(self.scope, self.task)
        ops = {
            "a": OpOutcome(
                "accepted", accepted_output("task-1", "a", 2, "a-value")
            ),
            "b": OpOutcome(
                "accepted",
                accepted_output("task-1", "b", 2, {"ok": True}),
            ),
        }
        finish = TaskResult(
            task_id="task-1",
            status="ready",
            source=OutputRef("b", ""),
            revision=2,
            value={"ok": True},
        )
        self.store.commit(
            self.scope,
            "task-1",
            1,
            StateChanges(ops=ops, finish=finish),
        )
        data = json.loads(self.read_state_text())
        # Подмена JSON-типа: true -> 1; Python-равенство сохраняется.
        self.assertIs(data["result"]["value"]["ok"], True)
        data["result"]["value"]["ok"] = 1
        self.write_state_text(json.dumps(data, ensure_ascii=False))
        with self.assertRaises(StateError) as ctx:
            self.store.load(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "corrupt_state")


class PreReplaceGuardTests(StateStoreTestCase):
    def test_guard_exception_cancels_replace_and_cleans_temp(self):
        self.store.create(self.scope, self.task)
        before = self.read_state_text()
        seen = {}

        with self.store.lease(self.scope, "task-1") as lease:
            def stop_guard():
                seen["snapshot"] = self.read_state_text()
                seen["names"] = sorted(
                    path.name for path in self.task_dir().iterdir()
                )
                raise RuntimeError("guard stop")

            with self.assertRaises(RuntimeError):
                lease.commit(
                    1, StateChanges(calls_used=1),
                    pre_replace_guard=stop_guard,
                )

            # Guard вызван после fsync временного файла, до os.replace.
            self.assertEqual(seen["snapshot"], before)
            self.assertTrue(
                any(name.endswith(".tmp") for name in seen["names"])
            )
            self.assertIn("lease.lock", seen["names"])
            # Исключение guard отменило замену: temp убран, снимок прежний.
            self.assertEqual(
                sorted(path.name for path in self.task_dir().iterdir()),
                ["lease.lock", "state.json"],
            )
            self.assertEqual(self.read_state_text(), before)
            self.assertEqual(lease.state().revision, 1)
            self.assertEqual(lease.state().calls_used, 0)

        # Guard возвращает управление — фиксация выполняется.
        with self.store.lease(self.scope, "task-1") as lease:
            observed = {}

            def allow_guard():
                observed["revision"] = lease.state().revision
                observed["names"] = sorted(
                    path.name for path in self.task_dir().iterdir()
                )

            state = lease.commit(
                1, StateChanges(calls_used=2),
                pre_replace_guard=allow_guard,
            )
            self.assertEqual(observed["revision"], 1)
            self.assertTrue(
                any(name.endswith(".tmp") for name in observed["names"])
            )
            self.assertEqual(state.revision, 2)
            self.assertEqual(state.calls_used, 2)
        self.assertEqual(
            self.store.load(self.scope, "task-1").calls_used, 2
        )
        self.assertEqual(
            sorted(path.name for path in self.task_dir().iterdir()),
            ["state.json"],
        )


class OpErrorsTests(StateStoreTestCase):
    def test_op_errors_roundtrip_and_sorted_serialization(self):
        self.store.create(self.scope, self.task)
        state = self.store.commit(
            self.scope,
            "task-1",
            1,
            StateChanges(
                ops={
                    "a": OpOutcome("failed"),
                    "b": OpOutcome("failed"),
                },
                op_errors={"b": "executor_error", "a": "unavailable"},
            ),
        )
        self.assertEqual(
            dict(state.op_errors),
            {"a": "unavailable", "b": "executor_error"},
        )
        loaded = self.store.load(self.scope, "task-1")
        self.assertEqual(loaded.op_errors["a"], "unavailable")
        self.assertEqual(loaded.op_errors["b"], "executor_error")
        self.assertEqual(self.store.load(self.scope, "task-1"), loaded)
        text = self.read_state_text()
        self.assertIn(
            '"op_errors":{"a":"unavailable","b":"executor_error"}', text
        )

    def test_op_errors_rejected_for_non_error_statuses(self):
        self.store.create(self.scope, self.task)
        before = self.read_state_text()
        output = accepted_output("task-1", "a", 2, None)
        bad_changes = [
            StateChanges(op_errors={"a": "unavailable"}),
            StateChanges(
                ops={"a": OpOutcome("accepted", output)},
                op_errors={"a": "unavailable"},
            ),
            StateChanges(
                ops={"a": OpOutcome("skipped")},
                op_errors={"a": "source_skipped"},
            ),
            StateChanges(
                ops={"a": OpOutcome("failed")},
                op_errors={"zzz": "unavailable"},
            ),
        ]
        for changes in bad_changes:
            with self.subTest(changes=changes):
                with self.assertRaises(StateError) as ctx:
                    self.store.commit(self.scope, "task-1", 1, changes)
                self.assertEqual(ctx.exception.code, "invalid_changes")
                self.assertEqual(self.read_state_text(), before)

    def test_op_errors_allowed_for_blocked_and_rejected(self):
        self.store.create(self.scope, self.task)
        state = self.store.commit(
            self.scope,
            "task-1",
            1,
            StateChanges(
                ops={
                    "a": OpOutcome("rejected"),
                    "b": OpOutcome("blocked"),
                },
                op_errors={
                    "a": "source_rejected",
                    "b": "dependency_not_accepted",
                },
            ),
        )
        self.assertEqual(
            dict(state.op_errors),
            {
                "a": "source_rejected",
                "b": "dependency_not_accepted",
            },
        )
        self.assertEqual(
            self.store.load(self.scope, "task-1").op_errors["b"],
            "dependency_not_accepted",
        )


class CorruptStateTests(StateStoreTestCase):
    def reset(self):
        path = self.state_path()
        if path.exists():
            path.unlink()
        return self.store.create(self.scope, self.task)

    def assert_corrupt(self, text=None, mutator=None):
        self.reset()
        if text is not None:
            self.write_state_text(text)
        else:
            data = json.loads(self.read_state_text())
            mutator(data)
            self.write_state_text(json.dumps(data, ensure_ascii=False))
        with self.assertRaises(StateError) as ctx:
            self.store.load(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "corrupt_state")

    def test_invalid_json_and_duplicate_keys(self):
        self.assert_corrupt(text="{")
        self.assert_corrupt(text="[]")
        self.reset()
        valid = self.read_state_text()
        duplicated = '{"schema_version":1,' + valid[1:]
        self.write_state_text(duplicated)
        with self.assertRaises(StateError) as ctx:
            self.store.load(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "corrupt_state")

    def test_wrong_shape(self):
        with self.subTest(case="missing_key"):
            self.assert_corrupt(mutator=lambda data: data.pop("ops"))
        with self.subTest(case="extra_key"):
            self.assert_corrupt(mutator=lambda data: data.update({"extra": 1}))
        with self.subTest(case="bad_revision"):
            self.assert_corrupt(mutator=lambda data: data.update({"revision": 0}))
        with self.subTest(case="bad_status"):
            self.assert_corrupt(mutator=lambda data: data.update({"status": "ready"}))
        with self.subTest(case="bad_task_id"):
            self.assert_corrupt(mutator=lambda data: data.update({"task_id": "other"}))
        with self.subTest(case="bad_scope"):
            self.assert_corrupt(
                mutator=lambda data: data["scope"].update({"variant": "X"})
            )
        with self.subTest(case="ops_key_mismatch"):
            self.assert_corrupt(
                mutator=lambda data: data["ops"].pop("b")
            )
        with self.subTest(case="result_while_running"):
            self.assert_corrupt(
                mutator=lambda data: data.update(
                    {
                        "result": {
                            "task_id": "task-1",
                            "status": "failed",
                            "source": {"op_id": "b", "pointer": ""},
                            "revision": None,
                            "value": None,
                            "error": None,
                        }
                    }
                )
            )
        with self.subTest(case="bad_op_status"):
            self.assert_corrupt(
                mutator=lambda data: data["ops"]["a"].update({"status": "weird"})
            )
        with self.subTest(case="unknown_scope_version"):
            self.assert_corrupt(
                mutator=lambda data: data.update({"schema_version": 2})
            )
        with self.subTest(case="missing_op_errors"):
            self.assert_corrupt(
                mutator=lambda data: data.pop("op_errors")
            )
        with self.subTest(case="op_errors_not_object"):
            self.assert_corrupt(
                mutator=lambda data: data.update({"op_errors": []})
            )
        with self.subTest(case="op_errors_unknown_op"):
            self.assert_corrupt(
                mutator=lambda data: data.update(
                    {"op_errors": {"zzz": "unavailable"}}
                )
            )
        with self.subTest(case="op_errors_for_pending"):
            self.assert_corrupt(
                mutator=lambda data: data.update(
                    {"op_errors": {"a": "unavailable"}}
                )
            )
        with self.subTest(case="op_errors_bad_value"):
            self.assert_corrupt(
                mutator=lambda data: (
                    data["ops"]["a"].update({"status": "failed"}),
                    data.update({"op_errors": {"a": 5}}),
                )
            )
        with self.subTest(case="op_errors_empty_value"):
            self.assert_corrupt(
                mutator=lambda data: (
                    data["ops"]["a"].update({"status": "failed"}),
                    data.update({"op_errors": {"a": ""}}),
                )
            )

    def test_accepted_output_revision_above_state_revision(self):
        self.store.create(self.scope, self.task)
        output = accepted_output("task-1", "a", 2, None)
        self.store.commit(
            self.scope,
            "task-1",
            1,
            StateChanges(ops={"a": OpOutcome("accepted", output)}),
        )
        data = json.loads(self.read_state_text())
        data["revision"] = 1
        self.write_state_text(json.dumps(data, ensure_ascii=False))
        with self.assertRaises(StateError) as ctx:
            self.store.load(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "corrupt_state")


class _SerializationFailingLease(TaskLease):
    """Lease, чей commit после проверок имитирует отказ сериализатора/диска."""

    def _serialize_state(self, state):
        raise ContractError("serialization_failed")


class _SerializationFailingStore(StateStore):
    def _make_lease(self, scope, task_id, token, lock_path):
        return _SerializationFailingLease(
            self, scope, task_id, token, lock_path
        )


class SerializationCommitTests(StateStoreTestCase):
    def test_serialization_failure_leaves_snapshot_untouched(self):
        store = _SerializationFailingStore(self.root)
        store.create(self.scope, self.task)
        before = self.read_state_text()
        output = accepted_output("task-1", "a", 2, "value")
        with self.assertRaises(ContractError) as ctx:
            store.commit(
                self.scope,
                "task-1",
                1,
                StateChanges(ops={"a": OpOutcome("accepted", output)}),
            )
        self.assertEqual(ctx.exception.code, "serialization_failed")
        self.assertEqual(self.read_state_text(), before)
        loaded = store.load(self.scope, "task-1")
        self.assertEqual(loaded.revision, 1)
        self.assertEqual(loaded.ops["a"].status, "pending")
        self.assertEqual(
            sorted(path.name for path in self.task_dir().iterdir()),
            ["state.json"],
        )

    @unittest.skipUnless(
        hasattr(sys, "get_int_max_str_digits")
        and 0 < sys.get_int_max_str_digits() < 4501,
        "глобальный лимит Python на длину int-строки недоступен или отключён",
    )
    def test_large_int_serialization_leaves_snapshot_untouched(self):
        self.store.create(self.scope, self.task)
        before = self.read_state_text()
        output = accepted_output("task-1", "a", 2, 10**4500)
        with self.assertRaises(ContractError) as ctx:
            self.store.commit(
                self.scope,
                "task-1",
                1,
                StateChanges(
                    ops={"a": OpOutcome("accepted", output)},
                    calls_used=1,
                ),
            )
        self.assertEqual(ctx.exception.code, "serialization_failed")
        self.assertEqual(self.read_state_text(), before)
        huge_output = accepted_output("task-1", "b", 2, {"x": [10**4500]})
        finish = TaskResult(
            task_id="task-1",
            status="ready",
            source=OutputRef("b", ""),
            revision=2,
            value={"x": [10**4500]},
        )
        with self.assertRaises(ContractError) as ctx:
            self.store.commit(
                self.scope,
                "task-1",
                1,
                StateChanges(
                    ops={
                        "a": OpOutcome("rejected"),
                        "b": OpOutcome("accepted", huge_output),
                    },
                    finish=finish,
                ),
            )
        self.assertEqual(ctx.exception.code, "serialization_failed")
        self.assertEqual(self.read_state_text(), before)
        self.assertEqual(self.store.load(self.scope, "task-1").revision, 1)


class AtomicAndCanonicalTests(StateStoreTestCase):
    def test_no_temp_files_and_canonical_content(self):
        self.store.create(self.scope, self.task)
        text = self.read_state_text()
        self.assertEqual(text, canonical_json(json.loads(text)))
        self.assertEqual(
            sorted(path.name for path in self.task_dir().iterdir()),
            ["state.json"],
        )
        output = accepted_output("task-1", "a", 2, {"b": 1, "a": [1, 2]})
        self.store.commit(
            self.scope,
            "task-1",
            1,
            StateChanges(ops={"a": OpOutcome("accepted", output)}, calls_used=1),
        )
        names = sorted(path.name for path in self.task_dir().iterdir())
        self.assertEqual(names, ["state.json"])
        text = self.read_state_text()
        self.assertEqual(text, canonical_json(json.loads(text)))
        data = json.loads(text)
        self.assertEqual(data["schema_version"], 1)
        self.assertEqual(data["revision"], 2)
        self.assertEqual(data["scope"], {
            "run_id": "r1", "variant": "W", "block_id": "b1"
        })
        self.assertEqual(
            data["plan"]["result_ref"]["$ref"],
            {"op_id": "b", "pointer": ""},
        )
        self.assertEqual(
            data["ops"]["a"]["output"],
            {"task_id": "task-1", "op_id": "a", "revision": 2,
             "value": {"a": [1, 2], "b": 1}},
        )
        self.assertEqual(data["op_errors"], {})


class ScopeTests(unittest.TestCase):
    def test_unsafe_scope_components_rejected(self):
        bad_values = [
            "",
            "   ",
            " a",
            "a ",
            "a/b",
            "a\\b",
            "a\0b",
            ".",
            "..",
            "bad\ud800text",
            5,
            None,
        ]
        for field_name in SCOPE_KEYS:
            for bad in bad_values:
                kwargs = {"run_id": "r1", "variant": "W", "block_id": "b1"}
                kwargs[field_name] = bad
                with self.subTest(field=field_name, value=bad):
                    with self.assertRaises(ContractError) as ctx:
                        ExecutionScope(**kwargs)
                    self.assertEqual(ctx.exception.code, "invalid_shape")
        scope = ExecutionScope("прогон-1", "вариант-W", "блок-б1")
        self.assertEqual(scope.variant, "вариант-W")

    def test_unsafe_task_id_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(tmp)
            scope = ExecutionScope("r1", "W", "b1")
            for bad in ("../x", "a/b", ".", "", " t"):
                with self.subTest(value=bad):
                    task = make_task([make_operation()], task_id=bad)
                    with self.assertRaises(ContractError) as ctx:
                        store.create(scope, task)
                    self.assertEqual(ctx.exception.code, "invalid_shape")
            with self.assertRaises(ContractError) as ctx:
                store.load(scope, "../x")
            self.assertEqual(ctx.exception.code, "invalid_shape")

    def test_encoded_component_length_limit(self):
        too_long = "A" * 128  # "~" + 256 hex = 257 байт
        allowed_long = "A" * 127  # "~" + 254 hex = 255 байт
        for field_name in SCOPE_KEYS:
            kwargs = {"run_id": "r1", "variant": "W", "block_id": "b1"}
            kwargs[field_name] = too_long
            with self.subTest(field=field_name):
                with self.assertRaises(ContractError) as ctx:
                    ExecutionScope(**kwargs)
                self.assertEqual(ctx.exception.code, "invalid_shape")
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(tmp)
            scope = ExecutionScope("r1", "W", allowed_long)
            path = store._task_dir(scope, "task-1")
            variant_component = path.parent.name
            self.assertEqual(
                len(variant_component.encode("utf-8")), 255
            )
            self.assertTrue(variant_component.startswith("~"))
            task = make_task(
                [make_operation("a")], task_id=allowed_long
            )
            state_path = store._state_path(scope, task.task_id)
            self.assertEqual(
                len(state_path.parent.name.encode("utf-8")), 255
            )
            # Слишком длинные закодированные компоненты — invalid_shape.
            bad_task = make_task(
                [make_operation("a")], task_id=too_long
            )
            attempts = (
                lambda: store._task_dir(scope, too_long),
                lambda: store._task_dir(scope, "a" * 256),
                lambda: store.create(scope, bad_task),
                lambda: store.load(scope, too_long),
                lambda: store.lease(scope, too_long),
            )
            for action in attempts:
                with self.assertRaises(ContractError) as ctx:
                    action()
                self.assertEqual(ctx.exception.code, "invalid_shape")


class IdentityScopeTests(StateStoreTestCase):
    def test_case_variant_scopes_are_distinct(self):
        scope1 = ExecutionScope("r1", "W", "block-1")
        scope2 = ExecutionScope("r1", "W", "Block-1")
        dir1 = self.store._task_dir(scope1, "task-1")
        dir2 = self.store._task_dir(scope2, "task-1")
        self.assertNotEqual(dir1, dir2)
        self.assertNotEqual(str(dir1).lower(), str(dir2).lower())

        self.store.create(scope1, self.task)
        # Загрузка через case-вариант не возвращает чужой снимок.
        with self.assertRaises(StateError) as ctx:
            self.store.load(scope2, "task-1")
        self.assertEqual(ctx.exception.code, "unknown_task")
        self.store.create(scope2, self.task)

        output = accepted_output("task-1", "a", 2, "v1")
        self.store.commit(
            scope1,
            "task-1",
            1,
            StateChanges(ops={"a": OpOutcome("accepted", output)}),
        )
        self.assertEqual(self.store.load(scope1, "task-1").revision, 2)
        self.assertEqual(self.store.load(scope2, "task-1").revision, 1)

        record = make_record(block_id="block-1")
        self.store.record_attempt(scope1, record)
        self.assertEqual(self.store.attempts(scope1, "task-1"), (record,))
        self.assertEqual(self.store.attempts(scope2, "task-1"), ())

    def test_foreign_journal_record_is_corrupt(self):
        self.store.create(self.scope, self.task)
        journal = self.task_dir() / "attempts.jsonl"
        for overrides in (
            {"task_id": "other-task"},
            {"block_id": "b2"},
        ):
            with self.subTest(overrides=overrides):
                journal.write_text(
                    attempt_json(**overrides) + "\n", encoding="utf-8"
                )
                with self.assertRaises(StateError) as ctx:
                    self.store.attempts(self.scope, "task-1")
                self.assertEqual(ctx.exception.code, "corrupt_journal")
                with self.assertRaises(StateError) as ctx:
                    self.store.record_attempt(
                        self.scope, make_record(op_id="b", attempt=9)
                    )
                self.assertEqual(ctx.exception.code, "corrupt_journal")

    def test_foreign_op_id_in_journal_is_corrupt(self):
        self.store.create(self.scope, self.task)
        journal = self.task_dir() / "attempts.jsonl"
        foreign = attempt_json(op_id="ghost")
        journal.write_text(foreign + "\n", encoding="utf-8")
        with self.assertRaises(StateError) as ctx:
            self.store.attempts(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "corrupt_journal")
        with self.assertRaises(StateError) as ctx:
            self.store.record_attempt(
                self.scope, make_record(op_id="b", attempt=9)
            )
        self.assertEqual(ctx.exception.code, "corrupt_journal")
        self.assertEqual(
            journal.read_text(encoding="utf-8"), foreign + "\n"
        )
        # attempts() для неизвестной задачи — unknown_task.
        with self.assertRaises(StateError) as ctx:
            self.store.attempts(self.scope, "missing")
        self.assertEqual(ctx.exception.code, "unknown_task")


class AttemptJournalTests(StateStoreTestCase):
    def test_record_and_read_roundtrip(self):
        self.store.create(self.scope, self.task)
        self.assertEqual(self.store.attempts(self.scope, "task-1"), ())
        first = make_record(route_reason="static_w_llm")
        second = make_record(
            op_id="b",
            attempt=1,
            status="failed",
            calls=0,
            route_id=None,
            executor_ref=None,
            backend_ref=None,
            route_reason=None,
            device=None,
            executor_version=None,
            error="timeout",
        )
        third = make_record(attempt=2, status="rejected", calls=0)
        self.store.record_attempt(self.scope, first)
        self.store.record_attempt(self.scope, second)
        self.store.record_attempt(self.scope, third)
        loaded = self.store.attempts(self.scope, "task-1")
        self.assertIsInstance(loaded, tuple)
        self.assertEqual(loaded, (first, second, third))
        journal = self.task_dir() / "attempts.jsonl"
        lines = journal.read_text(encoding="utf-8").split("\n")
        self.assertEqual(lines[-1], "")
        self.assertEqual(len(lines), 4)
        for line, record in zip(lines, (first, second, third)):
            data = json.loads(line)
            self.assertEqual(canonical_json(data), line)
            self.assertEqual(data["task_id"], "task-1")
            self.assertEqual(data["op_id"], record.op_id)
            self.assertEqual(
                data["duration_ns"],
                record.finished_ns - record.started_ns,
            )
            self.assertEqual(data["route_reason"], record.route_reason)
        self.assertEqual(
            json.loads(lines[0])["route_reason"], "static_w_llm"
        )
        self.assertEqual(json.loads(lines[1])["route_reason"], None)

    def test_lease_record_attempt_task_mismatch_and_bad_record(self):
        self.store.create(self.scope, self.task)
        with self.store.lease(self.scope, "task-1") as lease:
            with self.assertRaises(StateError) as ctx:
                lease.record_attempt(make_record(task_id="task-2"))
            self.assertEqual(ctx.exception.code, "invalid_attempt")
            with self.assertRaises(StateError) as ctx:
                lease.record_attempt(object())
            self.assertEqual(ctx.exception.code, "invalid_attempt")
        self.assertEqual(self.store.attempts(self.scope, "task-1"), ())

    def test_duplicate_attempt_and_invalid_identifiers(self):
        self.store.create(self.scope, self.task)
        self.store.record_attempt(self.scope, make_record())
        with self.assertRaises(StateError) as ctx:
            self.store.record_attempt(self.scope, make_record())
        self.assertEqual(ctx.exception.code, "duplicate_attempt")
        # Тот же op_id с другим номером попытки допустим.
        self.store.record_attempt(self.scope, make_record(attempt=2))
        for overrides in (
            {"run_id": "r2"},
            {"variant": "X"},
            {"block_id": "b2"},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(StateError) as ctx:
                    self.store.record_attempt(
                        self.scope,
                        make_record(op_id="b", **overrides),
                    )
                self.assertEqual(ctx.exception.code, "invalid_attempt")
        with self.assertRaises(StateError) as ctx:
            self.store.record_attempt(
                self.scope, make_record(task_id="missing")
            )
        self.assertEqual(ctx.exception.code, "unknown_task")
        # op_id вне плана текущего снимка под lease — invalid_attempt.
        with self.assertRaises(StateError) as ctx:
            self.store.record_attempt(self.scope, make_record(op_id="ghost"))
        self.assertEqual(ctx.exception.code, "invalid_attempt")
        self.assertEqual(
            len(self.store.attempts(self.scope, "task-1")), 2
        )

    def test_corrupt_journal(self):
        self.store.create(self.scope, self.task)
        journal = self.task_dir() / "attempts.jsonl"
        valid_data = {
            "run_id": "r1", "variant": "W", "block_id": "b1",
            "task_id": "task-1", "op_id": "a", "attempt": 1,
            "status": "accepted", "started_ns": 100, "finished_ns": 200,
            "duration_ns": 100, "calls": 1, "route_id": None,
            "executor_ref": None, "backend_ref": None,
            "route_reason": None, "device": None,
            "executor_version": None, "error": None,
        }
        valid = canonical_json(valid_data)
        cases = [
            "{bad",
            valid + "\n" + "{bad",
            valid + "\n\n" + valid,
            valid + "\n" + valid,
            valid + "\n" + canonical_json(
                {**valid_data, "status": "rejected"}
            ),
            "[]",
            '{"run_id":"r1","run_id":"r1"}',
            canonical_json({**valid_data, "extra": 1}),
            canonical_json({**valid_data, "attempt": 0}),
            canonical_json({**valid_data, "duration_ns": 999}),
        ]
        for content in cases:
            journal.write_text(content + "\n" if not content.endswith("\n") else content, encoding="utf-8")
            with self.subTest(content=content[:30]):
                with self.assertRaises(StateError) as ctx:
                    self.store.attempts(self.scope, "task-1")
                self.assertEqual(ctx.exception.code, "corrupt_journal")
                with self.assertRaises(StateError) as ctx:
                    self.store.record_attempt(
                        self.scope, make_record(op_id="b", attempt=9)
                    )
                self.assertEqual(ctx.exception.code, "corrupt_journal")

    def test_journal_missing_trailing_newline_is_corrupt(self):
        self.store.create(self.scope, self.task)
        journal = self.task_dir() / "attempts.jsonl"
        journal.write_text(attempt_json(), encoding="utf-8")
        with self.assertRaises(StateError) as ctx:
            self.store.attempts(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "corrupt_journal")
        with self.assertRaises(StateError) as ctx:
            self.store.record_attempt(
                self.scope, make_record(op_id="b", attempt=9)
            )
        self.assertEqual(ctx.exception.code, "corrupt_journal")
        self.assertEqual(journal.read_text(encoding="utf-8"), attempt_json())

    @unittest.skipIf(
        hasattr(os, "geteuid") and os.geteuid() == 0, "root игнорирует права"
    )
    def test_journal_write_failure(self):
        self.store.create(self.scope, self.task)
        journal = self.task_dir() / "attempts.jsonl"
        journal.write_text("", encoding="utf-8")
        os.chmod(journal, 0o400)
        try:
            with self.assertRaises(StateError) as ctx:
                self.store.record_attempt(self.scope, make_record())
            self.assertEqual(ctx.exception.code, "journal_write_failed")
        finally:
            os.chmod(journal, 0o600)
        self.assertEqual(self.store.attempts(self.scope, "task-1"), ())


class PathLengthTests(unittest.TestCase):
    def assert_path_length_error(self, action):
        with self.assertRaises(ContractError) as ctx:
            action()
        self.assertEqual(ctx.exception.code, "invalid_shape")
        self.assertEqual(ctx.exception.detail, "path_length")

    def test_full_path_length_limit_is_typed_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            short_scope = ExecutionScope("r1", "W", "b1")
            short_task = make_task([make_operation("a")], task_id="task-1")

            store = StateStore(base)
            store.create(short_scope, short_task)
            self.assertEqual(
                store.load(short_scope, "task-1").revision, 1
            )
            with store.lease(short_scope, "task-1") as lease:
                self.assertEqual(lease.state().revision, 1)
            self.assertEqual(store.attempts(short_scope, "task-1"), ())

            # Четыре длинных компонента (каждый ≤255 байт) в сумме
            # превышают PATH_MAX с резервом.
            long_component = "a" * 240
            long_scope = ExecutionScope(
                long_component, long_component, long_component
            )
            long_task = make_task(
                [make_operation("a")], task_id=long_component
            )
            for action in (
                lambda: store._task_dir(long_scope, long_component),
                lambda: store.create(long_scope, long_task),
                lambda: store.load(long_scope, long_component),
                lambda: store.lease(long_scope, long_component),
            ):
                self.assert_path_length_error(action)

            # Длинный root при коротких компонентах.
            long_root = (
                base
                / ("r" * 250)
                / ("r" * 250)
                / ("r" * 250)
                / ("r" * 250)
            )
            long_store = StateStore(long_root)
            for action in (
                lambda: long_store.create(short_scope, short_task),
                lambda: long_store.load(short_scope, "task-1"),
                lambda: long_store.lease(short_scope, "task-1"),
            ):
                self.assert_path_length_error(action)

            # Короткий путь проходит.
            short_store = StateStore(base / "short")
            short_store.create(short_scope, short_task)
            self.assertEqual(
                short_store.load(short_scope, "task-1").revision, 1
            )


class RootPathShapeErrorTests(unittest.TestCase):
    """root — доверенная предпосылка; ФС-ошибки пути типизированы."""

    def test_too_long_root_component_typed_invalid_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Один 256-байтный компонент root (короткий остаток пути):
            # путь длиннее ограничения компонента ФС (ENAMETOOLONG).
            long_root = Path(tmp) / ("r" * 256)
            store = StateStore(long_root)
            scope = ExecutionScope("r1", "W", "b1")
            task = make_task([make_operation("a")], task_id="task-1")

            # Единое поведение без ветвления по версии Python: проба пути
            # идёт через stat, поэтому lease/create/load одинаково дают
            # типизированный invalid_path.
            with self.assertRaises(StateError) as ctx:
                store.create(scope, task)
            self.assertEqual(ctx.exception.code, "invalid_path")

            with self.assertRaises(StateError) as ctx:
                store.lease(scope, "task-1")
            self.assertEqual(ctx.exception.code, "invalid_path")

            with self.assertRaises(StateError) as ctx:
                store.load(scope, "task-1")
            self.assertEqual(ctx.exception.code, "invalid_path")


class PathProbeTests(unittest.TestCase):
    """_path_exists: stat-probe без зависимости от версии Python."""

    def test_mapping_of_stat_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertFalse(_path_exists(base / "missing"))
            existing = base / "file"
            existing.write_text("x", encoding="utf-8")
            self.assertTrue(_path_exists(existing))
            # Родитель — файл: ENOTDIR трактуется как отсутствие пути.
            self.assertFalse(_path_exists(existing / "child"))

            # Shape errno имеет приоритет: invalid_path.
            with mock.patch.object(
                Path,
                "stat",
                side_effect=OSError(errno.ENAMETOOLONG, "too long"),
            ):
                with self.assertRaises(StateError) as ctx:
                    _path_exists(existing)
            self.assertEqual(ctx.exception.code, "invalid_path")

            # Прочие OSError (EIO и т.п.) — io_error.
            with mock.patch.object(
                Path, "stat", side_effect=OSError(errno.EIO, "io")
            ):
                with self.assertRaises(StateError) as ctx:
                    _path_exists(existing)
            self.assertEqual(ctx.exception.code, "io_error")


class FsBoundaryErrorTests(StateStoreTestCase):
    """Типизация ФС-границ store: сырых OSError через границу нет."""

    def assert_clean_dir(self, expected):
        self.assertEqual(
            sorted(path.name for path in self.task_dir().iterdir()),
            sorted(expected),
        )

    def test_create_mkdir_enospc_is_io_error_without_state(self):
        # Инъекция ниже уровня Path.mkdir: явная os.mkdir-логика store.
        with mock.patch(
            "harness.state.os.mkdir",
            side_effect=OSError(errno.ENOSPC, "no space"),
        ):
            with self.assertRaises(StateError) as ctx:
                self.store.create(self.scope, self.task)
        self.assertEqual(ctx.exception.code, "io_error")
        self.assertFalse(self.state_path().exists())
        self.assertFalse(self.task_dir().exists())

    def test_create_link_eacces_is_io_error_and_cleans_temp(self):
        with mock.patch(
            "harness.state.os.link",
            side_effect=OSError(errno.EACCES, "denied"),
        ):
            with self.assertRaises(StateError) as ctx:
                self.store.create(self.scope, self.task)
        self.assertEqual(ctx.exception.code, "io_error")
        self.assertFalse(self.state_path().exists())
        # Каталог создан mkdir, но временный файл убран.
        self.assert_clean_dir([])

    def test_create_open_eacces_is_io_error_without_temp(self):
        with mock.patch(
            "harness.state.os.open",
            side_effect=OSError(errno.EACCES, "denied"),
        ):
            with self.assertRaises(StateError) as ctx:
                self.store.create(self.scope, self.task)
        self.assertEqual(ctx.exception.code, "io_error")
        self.assertFalse(self.state_path().exists())
        self.assert_clean_dir([])

    def test_lease_open_eacces_is_io_error_without_lock(self):
        self.store.create(self.scope, self.task)
        lock_path = self.task_dir() / "lease.lock"
        with mock.patch(
            "harness.state.os.open",
            side_effect=OSError(errno.EACCES, "denied"),
        ):
            with self.assertRaises(StateError) as ctx:
                self.store.lease(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "io_error")
        self.assertFalse(lock_path.exists())
        self.assert_clean_dir(["state.json"])

    def test_lease_fsync_enospc_is_io_error_and_removes_lock(self):
        self.store.create(self.scope, self.task)
        lock_path = self.task_dir() / "lease.lock"
        with mock.patch(
            "harness.state.os.fsync",
            side_effect=OSError(errno.ENOSPC, "no space"),
        ):
            with self.assertRaises(StateError) as ctx:
                self.store.lease(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "io_error")
        self.assertFalse(lock_path.exists())
        self.assert_clean_dir(["state.json"])

    def test_commit_fsync_enospc_is_io_error_state_unchanged_lock_held(
        self,
    ):
        self.store.create(self.scope, self.task)
        before = self.read_state_text()
        with self.store.lease(self.scope, "task-1") as lease:
            with mock.patch(
                "harness.state.os.fsync",
                side_effect=OSError(errno.ENOSPC, "no space"),
            ):
                with self.assertRaises(StateError) as ctx:
                    lease.commit(1, StateChanges(calls_used=1))
            self.assertEqual(ctx.exception.code, "io_error")
            # Снимок не изменён, temp убран, lock удержан.
            self.assertEqual(self.read_state_text(), before)
            self.assertEqual(lease.state().revision, 1)
            self.assert_clean_dir(["lease.lock", "state.json"])
        self.assert_clean_dir(["state.json"])

    def test_commit_replace_eacces_is_io_error_and_cleans_temp(self):
        self.store.create(self.scope, self.task)
        before = self.read_state_text()
        with self.store.lease(self.scope, "task-1") as lease:
            with mock.patch(
                "harness.state.os.replace",
                side_effect=OSError(errno.EACCES, "denied"),
            ):
                with self.assertRaises(StateError) as ctx:
                    lease.commit(1, StateChanges(calls_used=1))
            self.assertEqual(ctx.exception.code, "io_error")
            self.assertEqual(self.read_state_text(), before)
            self.assertEqual(lease.state().revision, 1)
            self.assert_clean_dir(["lease.lock", "state.json"])

    def test_commit_shape_errno_has_priority_over_io_error(self):
        self.store.create(self.scope, self.task)
        before = self.read_state_text()
        with self.store.lease(self.scope, "task-1") as lease:
            with mock.patch(
                "harness.state.os.fsync",
                side_effect=OSError(errno.ENAMETOOLONG, "too long"),
            ):
                with self.assertRaises(StateError) as ctx:
                    lease.commit(1, StateChanges(calls_used=1))
            self.assertEqual(ctx.exception.code, "invalid_path")
            self.assertEqual(self.read_state_text(), before)
            self.assert_clean_dir(["lease.lock", "state.json"])

    def test_record_attempt_open_enospc_is_journal_write_failed(self):
        self.store.create(self.scope, self.task)
        with mock.patch(
            "harness.state.open",
            create=True,
            side_effect=OSError(errno.ENOSPC, "no space"),
        ):
            with self.assertRaises(StateError) as ctx:
                self.store.record_attempt(self.scope, make_record())
        self.assertEqual(ctx.exception.code, "journal_write_failed")
        self.assertEqual(self.store.attempts(self.scope, "task-1"), ())

    def test_record_attempt_open_enametoolong_is_invalid_path(self):
        self.store.create(self.scope, self.task)
        with mock.patch(
            "harness.state.open",
            create=True,
            side_effect=OSError(errno.ENAMETOOLONG, "too long"),
        ):
            with self.assertRaises(StateError) as ctx:
                self.store.record_attempt(self.scope, make_record())
        self.assertEqual(ctx.exception.code, "invalid_path")
        self.assertEqual(self.store.attempts(self.scope, "task-1"), ())

    def test_record_attempt_journal_fsync_failure(self):
        self.store.create(self.scope, self.task)
        before = self.read_state_text()
        lease = self.store.lease(self.scope, "task-1")
        journal = self.task_dir() / "attempts.jsonl"
        real_fsync = os.fsync
        seen = {"journal_fsync": 0}

        def side_effect(fd):
            # Детерминированное отличие журнала от снимка: сравниваем
            # (st_dev, st_ino) открытого fd с файлом журнала.
            try:
                fd_stat = os.fstat(fd)
                journal_stat = os.stat(journal)
            except OSError:
                return real_fsync(fd)
            if (
                fd_stat.st_dev == journal_stat.st_dev
                and fd_stat.st_ino == journal_stat.st_ino
            ):
                seen["journal_fsync"] += 1
                raise OSError(errno.ENOSPC, "no space")
            return real_fsync(fd)

        try:
            with mock.patch(
                "harness.state.os.fsync", side_effect=side_effect
            ):
                with self.assertRaises(StateError) as ctx:
                    lease.record_attempt(make_record())
            self.assertEqual(ctx.exception.code, "journal_write_failed")
            self.assertEqual(seen["journal_fsync"], 1)
            # Снимок не изменён; откат JSONL не обещается: строка могла
            # остаться полной или частичной, но не записана дважды.
            self.assertEqual(self.read_state_text(), before)
            raw = journal.read_bytes() if journal.exists() else b""
            self.assertLessEqual(raw.count(b"\n"), 1)
        finally:
            lease.release()


class EnsureDirTests(StateStoreTestCase):
    """Явная mkdir/stat-логика без version-dependent Path.mkdir."""

    def create_with_mkdir_stat(self, stat_effect):
        with mock.patch(
            "harness.state.os.mkdir",
            side_effect=FileExistsError(errno.EEXIST, "exists"),
        ):
            with mock.patch("harness.state.os.stat", side_effect=stat_effect):
                with self.assertRaises(StateError) as ctx:
                    self.store.create(self.scope, self.task)
        return ctx.exception

    def test_mkdir_eexist_stat_enametoolong_is_invalid_path(self):
        error = self.create_with_mkdir_stat(
            OSError(errno.ENAMETOOLONG, "too long")
        )
        self.assertEqual(error.code, "invalid_path")
        self.assertFalse(self.state_path().exists())

    def test_mkdir_eexist_stat_eio_is_io_error(self):
        error = self.create_with_mkdir_stat(OSError(errno.EIO, "io"))
        self.assertEqual(error.code, "io_error")
        self.assertFalse(self.state_path().exists())

    def test_mkdir_eexist_stat_non_dir_is_io_error(self):
        regular_file = mock.Mock(st_mode=stat.S_IFREG)
        with mock.patch(
            "harness.state.os.mkdir",
            side_effect=FileExistsError(errno.EEXIST, "exists"),
        ):
            with mock.patch(
                "harness.state.os.stat", return_value=regular_file
            ):
                with self.assertRaises(StateError) as ctx:
                    self.store.create(self.scope, self.task)
        self.assertEqual(ctx.exception.code, "io_error")
        self.assertFalse(self.state_path().exists())

    def test_mkdir_nested_dirs_created(self):
        state = self.store.create(self.scope, self.task)
        self.assertEqual(state.revision, 1)
        self.assertTrue(self.task_dir().is_dir())
        self.assertTrue(self.state_path().exists())
        # Повторное создание в другой области переиспользует существующих
        # предков (mkdir → FileExistsError → stat-каталог → продолжить).
        other = ExecutionScope("r1", "W", "b2")
        state2 = self.store.create(other, self.task)
        self.assertEqual(state2.revision, 1)
        self.assertTrue(self.store._task_dir(other, "task-1").is_dir())
        self.assertEqual(
            sorted(path.name for path in self.task_dir().iterdir()),
            ["state.json"],
        )


class CleanupFailureTests(StateStoreTestCase):
    """Best-effort close/unlink: вторичный сбой не маскирует первичный."""

    def failing_fdopen(self):
        real_fdopen = os.fdopen

        class FailingHandle:
            def __init__(self, handle):
                self._handle = handle

            def write(self, payload):
                raise OSError(errno.ENOSPC, "no space")

            def flush(self):
                pass

            def fileno(self):
                return self._handle.fileno()

            def close(self):
                try:
                    self._handle.close()
                finally:
                    raise OSError(errno.EIO, "close failed")

        def fake_fdopen(fd, mode):
            return FailingHandle(real_fdopen(fd, mode))

        return mock.patch("harness.state.os.fdopen", side_effect=fake_fdopen)

    def close_failing_fdopen(self):
        """write/flush/fsync успешны, close бросает OSError(EIO)."""
        real_fdopen = os.fdopen

        class CloseFailingHandle:
            def __init__(self, handle):
                self._handle = handle

            def write(self, payload):
                return self._handle.write(payload)

            def flush(self):
                return self._handle.flush()

            def fileno(self):
                return self._handle.fileno()

            def close(self):
                try:
                    self._handle.close()
                finally:
                    raise OSError(errno.EIO, "close failed")

        def fake_fdopen(fd, mode):
            return CloseFailingHandle(real_fdopen(fd, mode))

        return mock.patch("harness.state.os.fdopen", side_effect=fake_fdopen)

    def test_lease_write_and_close_failure_is_io_error_and_lock_removed(
        self,
    ):
        self.store.create(self.scope, self.task)
        lock_path = self.task_dir() / "lease.lock"
        with self.failing_fdopen():
            with self.assertRaises(StateError) as ctx:
                self.store.lease(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "io_error")
        self.assertNotIsInstance(ctx.exception, OSError)
        self.assertFalse(lock_path.exists())
        self.assertEqual(
            sorted(path.name for path in self.task_dir().iterdir()),
            ["state.json"],
        )

    def test_close_only_failure_does_not_mask_success(self):
        lock_path = self.task_dir() / "lease.lock"
        with self.close_failing_fdopen():
            state = self.store.create(self.scope, self.task)
        self.assertEqual(state.revision, 1)
        self.assertEqual(self.store.load(self.scope, "task-1"), state)
        with self.close_failing_fdopen():
            lease = self.store.lease(self.scope, "task-1")
        self.assertTrue(lock_path.exists())
        try:
            with self.close_failing_fdopen():
                committed = lease.commit(1, StateChanges(calls_used=1))
            self.assertEqual(committed.revision, 2)
            self.assertEqual(committed.calls_used, 1)
            self.assertEqual(lease.state().revision, 2)
            self.assertTrue(lock_path.exists())
            self.assertEqual(
                sorted(path.name for path in self.task_dir().iterdir()),
                ["lease.lock", "state.json"],
            )
        finally:
            lease.release()
        self.assertFalse(lock_path.exists())
        self.assertEqual(
            sorted(path.name for path in self.task_dir().iterdir()),
            ["state.json"],
        )

    def test_create_write_and_close_failure_is_io_error_and_temp_removed(
        self,
    ):
        with self.failing_fdopen():
            with self.assertRaises(StateError) as ctx:
                self.store.create(self.scope, self.task)
        self.assertEqual(ctx.exception.code, "io_error")
        self.assertFalse(self.state_path().exists())
        self.assertEqual(
            sorted(path.name for path in self.task_dir().iterdir()), []
        )

    def test_commit_write_and_close_failure_is_io_error_state_unchanged(
        self,
    ):
        self.store.create(self.scope, self.task)
        before = self.read_state_text()
        with self.store.lease(self.scope, "task-1") as lease:
            with self.failing_fdopen():
                with self.assertRaises(StateError) as ctx:
                    lease.commit(1, StateChanges(calls_used=1))
            self.assertEqual(ctx.exception.code, "io_error")
            self.assertEqual(self.read_state_text(), before)
            self.assertEqual(lease.state().revision, 1)
            self.assertEqual(
                sorted(path.name for path in self.task_dir().iterdir()),
                ["lease.lock", "state.json"],
            )
        self.assertEqual(
            sorted(path.name for path in self.task_dir().iterdir()),
            ["state.json"],
        )

    def test_unlink_failure_does_not_mask_create_link_error(self):
        with mock.patch(
            "harness.state.os.link",
            side_effect=OSError(errno.EACCES, "denied"),
        ):
            with mock.patch(
                "harness.state.os.unlink",
                side_effect=OSError(errno.EIO, "unlink failed"),
            ):
                with self.assertRaises(StateError) as ctx:
                    self.store.create(self.scope, self.task)
        self.assertEqual(ctx.exception.code, "io_error")
        self.assertFalse(self.state_path().exists())
        # Остаточный temp (сбой очистки не меняет первичный код).
        names = sorted(path.name for path in self.task_dir().iterdir())
        self.assertEqual(len(names), 1)
        self.assertTrue(names[0].endswith(".tmp"))

    def test_unlink_failure_does_not_mask_task_exists(self):
        self.store.create(self.scope, self.task)
        before = self.read_state_text()
        with mock.patch(
            "harness.state.os.unlink",
            side_effect=OSError(errno.EIO, "unlink failed"),
        ):
            with self.assertRaises(StateError) as ctx:
                self.store.create(self.scope, self.task)
        self.assertEqual(ctx.exception.code, "task_exists")
        self.assertEqual(self.read_state_text(), before)
        names = sorted(path.name for path in self.task_dir().iterdir())
        self.assertEqual(len(names), 2)
        self.assertIn("state.json", names)
        self.assertTrue(any(name.endswith(".tmp") for name in names))

    def test_unlink_failure_keeps_lease_held_and_primary_io_error(self):
        self.store.create(self.scope, self.task)
        lock_path = self.task_dir() / "lease.lock"
        with mock.patch(
            "harness.state.os.fsync",
            side_effect=OSError(errno.ENOSPC, "no space"),
        ):
            with mock.patch(
                "harness.state.os.unlink",
                side_effect=OSError(errno.EIO, "unlink failed"),
            ):
                with self.assertRaises(StateError) as ctx:
                    self.store.lease(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "io_error")
        # Остаточный lock виден как lease_held при следующем захвате.
        self.assertTrue(lock_path.exists())
        with self.assertRaises(StateError) as ctx:
            self.store.lease(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "lease_held")
        lock_path.unlink()

    def test_unlink_failure_does_not_mask_commit_replace_error(self):
        self.store.create(self.scope, self.task)
        before = self.read_state_text()
        with self.store.lease(self.scope, "task-1") as lease:
            with mock.patch(
                "harness.state.os.replace",
                side_effect=OSError(errno.EACCES, "denied"),
            ):
                with mock.patch(
                    "harness.state.os.unlink",
                    side_effect=OSError(errno.EIO, "unlink failed"),
                ):
                    with self.assertRaises(StateError) as ctx:
                        lease.commit(1, StateChanges(calls_used=1))
            self.assertEqual(ctx.exception.code, "io_error")
            self.assertEqual(self.read_state_text(), before)
            self.assertEqual(lease.state().revision, 1)
            names = sorted(
                path.name for path in self.task_dir().iterdir()
            )
            self.assertEqual(len(names), 3)
            self.assertIn("lease.lock", names)
            self.assertIn("state.json", names)
            self.assertTrue(any(name.endswith(".tmp") for name in names))
        names = sorted(path.name for path in self.task_dir().iterdir())
        self.assertEqual(len(names), 2)
        self.assertIn("state.json", names)
        self.assertTrue(any(name.endswith(".tmp") for name in names))


class DirectReadErrorTests(StateStoreTestCase):
    """Адресные errno прямых чтений снимка и журнала."""

    def setUp(self):
        super().setUp()
        self.store.create(self.scope, self.task)

    def state_patch(self, make_error):
        return patch_path_method(
            "read_bytes",
            lambda path: path.name == "state.json",
            make_error,
        )

    def journal_patch(self, make_error):
        return patch_path_method(
            "read_bytes",
            lambda path: path.name == "attempts.jsonl",
            make_error,
        )

    def test_load_eio_is_corrupt_state(self):
        with self.state_patch(lambda: OSError(errno.EIO, "io")):
            with self.assertRaises(StateError) as ctx:
                self.store.load(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "corrupt_state")

    def test_load_enametoolong_is_invalid_path(self):
        with self.state_patch(
            lambda: OSError(errno.ENAMETOOLONG, "too long")
        ):
            with self.assertRaises(StateError) as ctx:
                self.store.load(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "invalid_path")

    def test_load_enoent_is_unknown_task(self):
        with self.state_patch(
            lambda: FileNotFoundError(errno.ENOENT, "missing")
        ):
            with self.assertRaises(StateError) as ctx:
                self.store.load(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "unknown_task")

    def test_attempts_eio_is_corrupt_journal(self):
        with self.journal_patch(lambda: OSError(errno.EIO, "io")):
            with self.assertRaises(StateError) as ctx:
                self.store.attempts(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "corrupt_journal")

    def test_attempts_enametoolong_is_invalid_path(self):
        with self.journal_patch(
            lambda: OSError(errno.ENAMETOOLONG, "too long")
        ):
            with self.assertRaises(StateError) as ctx:
                self.store.attempts(self.scope, "task-1")
        self.assertEqual(ctx.exception.code, "invalid_path")

    def test_attempts_enoent_is_empty_tuple(self):
        with self.journal_patch(
            lambda: FileNotFoundError(errno.ENOENT, "missing")
        ):
            self.assertEqual(
                self.store.attempts(self.scope, "task-1"), ()
            )


class StateModelTests(unittest.TestCase):
    def test_state_error_format(self):
        error = StateError("lease_held")
        self.assertEqual(error.code, "lease_held")
        self.assertEqual(str(error), "state_error code=lease_held")
        detailed = StateError("corrupt_state", "state")
        self.assertEqual(
            str(detailed), "state_error code=corrupt_state detail=state"
        )

    def test_state_changes_freezes_ops_and_rejects_bad_types(self):
        changes = StateChanges(ops={"a": OpOutcome("rejected")})
        with self.assertRaises(TypeError):
            changes.ops["a"] = OpOutcome("failed")
        with self.assertRaises(ContractError) as ctx:
            StateChanges(ops={"a": "not-outcome"})
        self.assertEqual(ctx.exception.code, "invalid_shape")
        with self.assertRaises(ContractError) as ctx:
            StateChanges(calls_used=-1)
        self.assertEqual(ctx.exception.code, "invalid_shape")
        with self.assertRaises(ContractError) as ctx:
            StateChanges(error=5)
        self.assertEqual(ctx.exception.code, "invalid_shape")
        changes = StateChanges(op_errors={"a": "unavailable"})
        self.assertEqual(changes.op_errors["a"], "unavailable")
        with self.assertRaises(TypeError):
            changes.op_errors["a"] = "other"
        with self.assertRaises(ContractError) as ctx:
            StateChanges(op_errors={"a": 5})
        self.assertEqual(ctx.exception.code, "invalid_shape")
        with self.assertRaises(ContractError) as ctx:
            StateChanges(op_errors={"a": ""})
        self.assertEqual(ctx.exception.code, "invalid_shape")
        with self.assertRaises(ContractError) as ctx:
            StateChanges(op_errors=[])
        self.assertEqual(ctx.exception.code, "invalid_shape")

    def test_task_state_op_errors_invariants(self):
        from harness import TaskState

        scope = ExecutionScope("r1", "W", "b1")
        task = make_task([make_operation("a"), make_operation("b")])

        def build(ops, op_errors):
            return TaskState(
                scope=scope,
                task_id="task-1",
                revision=2,
                status="running",
                plan=task,
                ops=ops,
                calls_used=1,
                result=None,
                error=None,
                op_errors=op_errors,
            )

        good = build(
            {"a": OpOutcome("failed"), "b": OpOutcome("pending")},
            {"a": "unavailable"},
        )
        self.assertEqual(good.op_errors["a"], "unavailable")
        bad_cases = [
            (
                {"a": OpOutcome("failed"), "b": OpOutcome("pending")},
                {"a": "unavailable", "zzz": "unavailable"},
            ),
            (
                {"a": OpOutcome("pending"), "b": OpOutcome("pending")},
                {"a": "unavailable"},
            ),
            (
                {"a": OpOutcome("skipped"), "b": OpOutcome("pending")},
                {"a": "source_skipped"},
            ),
            (
                {"a": OpOutcome("failed"), "b": OpOutcome("pending")},
                {"a": ""},
            ),
            (
                {"a": OpOutcome("failed"), "b": OpOutcome("pending")},
                {"a": 5},
            ),
            (
                {"a": OpOutcome("failed"), "b": OpOutcome("pending")},
                [],
            ),
        ]
        for ops, op_errors in bad_cases:
            with self.subTest(op_errors=op_errors):
                with self.assertRaises(ContractError) as ctx:
                    build(ops, op_errors)
                self.assertEqual(ctx.exception.code, "invalid_shape")
        output = accepted_output("task-1", "a", 2, None)
        with self.assertRaises(ContractError) as ctx:
            build(
                {"a": OpOutcome("accepted", output), "b": OpOutcome("pending")},
                {"a": "unavailable"},
            )
        self.assertEqual(ctx.exception.code, "invalid_shape")

    def test_task_state_invariants(self):
        scope = ExecutionScope("r1", "W", "b1")
        task = make_task([make_operation("a")])
        from harness import TaskState

        good = TaskState(
            scope=scope,
            task_id="task-1",
            revision=1,
            status="running",
            plan=task,
            ops={"a": OpOutcome("pending")},
            calls_used=0,
            result=None,
            error=None,
        )
        self.assertEqual(good.revision, 1)
        # running с result → нарушение
        with self.assertRaises(ContractError) as ctx:
            TaskState(
                scope=scope,
                task_id="task-1",
                revision=1,
                status="running",
                plan=task,
                ops={"a": OpOutcome("pending")},
                calls_used=0,
                result=TaskResult(
                    task_id="task-1",
                    status="failed",
                    source=OutputRef("a", ""),
                    revision=None,
                    value=None,
                ),
                error=None,
            )
        self.assertEqual(ctx.exception.code, "invalid_shape")
        # ops не совпадают с планом
        with self.assertRaises(ContractError) as ctx:
            TaskState(
                scope=scope,
                task_id="task-1",
                revision=1,
                status="running",
                plan=task,
                ops={"b": OpOutcome("pending")},
                calls_used=0,
                result=None,
                error=None,
            )
        self.assertEqual(ctx.exception.code, "invalid_shape")


if __name__ == "__main__":
    unittest.main()
