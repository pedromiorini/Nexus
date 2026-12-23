import unittest

from core.deferred_task_queue import DeferredTaskQueue


class DeferredSnapshotAttemptBoundaryContractTests(unittest.TestCase):
    def test_restore_rejects_pending_task_at_attempt_limit_atomically(self):
        source = DeferredTaskQueue(max_attempts=1, max_size=2)
        source.enqueue("already exhausted")
        snapshot = source.export_snapshot()
        snapshot["tasks"][0]["attempts"] = 1

        target = DeferredTaskQueue(max_attempts=1, max_size=2)
        retained = target.enqueue("keep this task")
        before = target.statistics().copy()

        with self.assertRaises(ValueError):
            target.restore_snapshot(snapshot, replace=True)

        self.assertEqual(target.statistics(), before)
        self.assertEqual(target._tasks[retained.task_id].prompt, "keep this task")
        self.assertEqual(target.recheck_and_pop(False).task_id, retained.task_id)


if __name__ == "__main__":
    unittest.main()
