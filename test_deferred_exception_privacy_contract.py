import json
import unittest
from types import SimpleNamespace as NS

from core.constitutional_brain import CentralRouter
from core.deferred_task_queue import DeferredTaskQueue


CANARY = "DEFERRED_EXCEPTION_CANARY_5a91"
PROMPT = "public context " * 8 + CANARY + " private suffix " * 6
INTERNAL_FRAGMENT = PROMPT[PROMPT.index(CANARY) :]
TRANSFORMED_CANARY = CANARY.encode("utf-8").hex()
EXCEPTION_MESSAGE = (
    f"processor failed with {INTERNAL_FRAGMENT}; repr={CANARY!r}; "
    f"hex={TRANSFORMED_CANARY}"
)
IDENTIFYING_FRAGMENTS = (
    EXCEPTION_MESSAGE,
    INTERNAL_FRAGMENT,
    repr(CANARY),
    TRANSFORMED_CANARY,
)


class DeferredExceptionPrivacyContractTests(unittest.TestCase):
    def assert_safe_snapshot(self, queue, task, expected_reason):
        self.assertEqual(DeferredTaskQueue.SNAPSHOT_SCHEMA, "nexus.deferred_task_queue.v1")
        snapshot = queue.export_snapshot()
        self.assertEqual(snapshot["schema"], DeferredTaskQueue.SNAPSHOT_SCHEMA)
        self.assertEqual(len(snapshot["tasks"]), 1)
        exported_task = snapshot["tasks"][0]
        self.assertEqual(
            set(exported_task),
            {
                "task_id",
                "prompt",
                "context",
                "priority",
                "created_at",
                "attempts",
                "max_attempts",
                "last_reason",
            },
        )
        self.assertEqual(exported_task["prompt"], task.prompt)
        self.assertEqual(exported_task["last_reason"], expected_reason)
        self.assertEqual(task.last_reason, expected_reason)

        encoded = queue.export_snapshot(as_json=True)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["schema"], DeferredTaskQueue.SNAPSHOT_SCHEMA)
        self.assertEqual(decoded["tasks"][0]["prompt"], task.prompt)
        serialized_reason = json.dumps(decoded["tasks"][0]["last_reason"])
        for fragment in IDENTIFYING_FRAGMENTS:
            with self.subTest(fragment=fragment):
                self.assertNotIn(fragment, exported_task["last_reason"])
                self.assertNotIn(fragment, serialized_reason)

        restored = DeferredTaskQueue(
            max_attempts=queue.max_attempts,
            max_size=queue.max_size,
        )
        self.assertEqual(restored.restore_snapshot(encoded)["restored"], 1)
        restored_task = restored.export_snapshot()["tasks"][0]
        self.assertEqual(restored_task["prompt"], task.prompt)
        self.assertEqual(restored_task["last_reason"], expected_reason)
        return encoded

    def test_processor_exception_retry_and_snapshot_keep_only_safe_diagnostic(self):
        queue = DeferredTaskQueue(max_attempts=2)
        task = queue.enqueue(PROMPT)
        failures = []

        def processor(_task):
            raise RuntimeError(EXCEPTION_MESSAGE)

        first = queue.consume(processor, on_failure=failures.append)

        self.assertEqual(first["processed"], 1)
        self.assertEqual(first["retried"], 1)
        self.assertEqual(first["discarded"], 0)
        self.assertEqual(queue.statistics()["depth"], 1)
        self.assertEqual(len(failures), 1)
        self.assertIs(failures[0], task)
        self.assert_safe_snapshot(
            queue,
            task,
            "RuntimeError in deferred task processor",
        )

        second = queue.consume(processor)
        self.assertEqual(second["processed"], 1)
        self.assertEqual(second["retried"], 0)
        self.assertEqual(second["discarded"], 1)
        self.assertEqual(queue.statistics()["depth"], 0)
        self.assertEqual(queue.statistics()["discarded"], 1)
        self.assertEqual(
            task.last_reason,
            "RuntimeError in deferred task processor",
        )

    def test_router_reprocess_exception_retry_and_snapshot_keep_safe_diagnostic(self):
        router = CentralRouter.__new__(CentralRouter)
        router.deferred_queue = DeferredTaskQueue(max_attempts=2)
        router.stats = {
            "deferred_reprocessing": {
                "attempts": 0,
                "completed": 0,
                "failed": 0,
                "discarded": 0,
                "total_latency_ms": 0.0,
            },
            "reprocessing_policy": {
                "state": "active",
                "paused_until": 0.0,
                "cooldown_seconds": 30.0,
                "last_reason": "",
            },
        }
        router.vram_guard = NS(evaluate=lambda: NS(action="normal"))
        router.vita_bridge = None

        def fail_route(_prompt, _context, *, _deferred_reprocess=False):
            raise RuntimeError(EXCEPTION_MESSAGE)

        router._route = fail_route
        task = router.deferred_queue.enqueue(PROMPT)

        first = router.reprocess_deferred_tasks()

        self.assertEqual(first["processed"], 1)
        self.assertEqual(first["retried"], 1)
        self.assertEqual(first["discarded"], 0)
        self.assertEqual(router.stats["deferred_reprocessing"]["failed"], 1)
        self.assert_safe_snapshot(
            router.deferred_queue,
            task,
            "RuntimeError in deferred reprocess",
        )

        second = router.reprocess_deferred_tasks()
        self.assertEqual(second["processed"], 1)
        self.assertEqual(second["retried"], 0)
        self.assertEqual(second["discarded"], 1)
        self.assertEqual(router.stats["deferred_reprocessing"]["failed"], 2)
        self.assertEqual(router.stats["deferred_reprocessing"]["discarded"], 1)
        self.assertEqual(
            task.last_reason,
            "RuntimeError in deferred reprocess",
        )

    def test_failed_reprocess_reason_is_not_retained_or_returned(self):
        router = CentralRouter.__new__(CentralRouter)
        router.deferred_queue = DeferredTaskQueue(max_attempts=2)
        router.stats = {
            "deferred_reprocessing": {
                "attempts": 0,
                "completed": 0,
                "failed": 0,
                "discarded": 0,
                "total_latency_ms": 0.0,
            },
            "reprocessing_policy": {
                "state": "active",
                "paused_until": 0.0,
                "cooldown_seconds": 30.0,
                "last_reason": "",
            },
        }
        router.vram_guard = NS(evaluate=lambda: NS(action="normal"))
        router.vita_bridge = None

        def fail_route(_prompt, _context, *, _deferred_reprocess=False):
            return {"success": False, "reason": EXCEPTION_MESSAGE}

        router._route = fail_route
        task = router.deferred_queue.enqueue(PROMPT)

        first = router.reprocess_deferred_tasks()

        self.assertEqual(first["retried"], 1)
        self.assertEqual(task.last_reason, "deferred reprocess did not succeed")
        for fragment in IDENTIFYING_FRAGMENTS:
            self.assertNotIn(fragment, task.last_reason)
            self.assertNotIn(fragment, repr(first))

        second = router.reprocess_deferred_tasks()
        self.assertEqual(second["retried"], 0)
        self.assertEqual(second["discarded"], 1)
        self.assertEqual(task.last_reason, "deferred reprocess did not succeed")

    def test_restored_snapshot_task_id_is_not_echoed_in_callback_errors(self):
        source = DeferredTaskQueue()
        source.enqueue(PROMPT)
        snapshot = source.export_snapshot()
        snapshot["tasks"][0]["task_id"] = PROMPT
        self.assertEqual(snapshot["schema"], "nexus.deferred_task_queue.v1")
        self.assertEqual(snapshot["tasks"][0]["task_id"], PROMPT)
        self.assertEqual(snapshot["tasks"][0]["prompt"], PROMPT)

        queue = DeferredTaskQueue(
            max_attempts=source.max_attempts,
            max_size=source.max_size,
        )
        self.assertEqual(queue.restore_snapshot(snapshot)["restored"], 1)
        restored_task = queue.export_snapshot()["tasks"][0]
        self.assertEqual(restored_task["task_id"], PROMPT)
        self.assertEqual(restored_task["prompt"], PROMPT)

        def broken_callback(_task):
            raise RuntimeError("callback failed")

        result = queue.consume(lambda _task: True, on_success=broken_callback)

        self.assertEqual(result["completed"], 1)
        self.assertEqual(
            result["callback_errors"][0],
            {
                "callback": "on_success",
                "task_id": "",
                "exception": "RuntimeError",
            },
        )
        for fragment in (CANARY, *IDENTIFYING_FRAGMENTS):
            self.assertNotIn(fragment, repr(result["callback_errors"]))

    def test_callback_error_does_not_publish_dynamic_exception_class_name(self):
        queue = DeferredTaskQueue()
        queue.enqueue(PROMPT)
        prompt_named_exception = type(CANARY, (RuntimeError,), {})

        def broken_callback(_task):
            raise prompt_named_exception(EXCEPTION_MESSAGE)

        result = queue.consume(lambda _task: True, on_success=broken_callback)

        self.assertEqual(result["completed"], 1)
        self.assertEqual(
            result["callback_errors"][0]["exception"],
            "RuntimeError",
        )
        for fragment in (CANARY, *IDENTIFYING_FRAGMENTS):
            self.assertNotIn(fragment, repr(result["callback_errors"]))


if __name__ == "__main__":
    unittest.main()
