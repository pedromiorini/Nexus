import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

from core.constitutional_brain import CentralRouter, ModuleType, RealImmutableLog


class RoutedRequestLogPrivacyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="routed-request-privacy-")
        self.addCleanup(self.tmp.cleanup)
        self.db_path = Path(self.tmp.name) / "events.sqlite3"

    def test_short_and_long_prompts_are_excluded_from_event_and_sqlite(self):
        short_prompt = "SHORT_PRIVATE_CANARY_7f32: account recovery details"
        long_prompt = (
            "LONG_PRIVATE_CANARY_91ac: "
            + "ordinary private request text " * 12
            + "LATE_PRIVATE_CANARY_c024"
        )
        prompts = (short_prompt, long_prompt)
        log = RealImmutableLog(str(self.db_path))
        self.addCleanup(log.close)
        router = CentralRouter.__new__(CentralRouter)

        results = [
            router._invoke_module(ModuleType.LOG, log, prompt, {})
            for prompt in prompts
        ]

        rows = log.conn.execute(
            "SELECT event_type, event_data, content_hash "
            "FROM log_entries ORDER BY sequence"
        ).fetchall()
        self.assertEqual([row[0] for row in rows], ["ROUTED_REQUEST"] * 2)
        self.assertEqual([json.loads(row[1]) for row in rows], [{}, {}])
        self.assertEqual(results, [{"hash": row[2]} for row in rows])
        self.assertTrue(log.verify_chain()["ok"])

        log.close()
        database_bytes = self.db_path.read_bytes()
        for canary in (
            "SHORT_PRIVATE_CANARY_7f32",
            "LONG_PRIVATE_CANARY_91ac",
            "LATE_PRIVATE_CANARY_c024",
        ):
            self.assertNotIn(canary.encode(), database_bytes)

    def test_logger_failure_remains_a_failed_stage_without_prompt_leak(self):
        prompt = "LOGGER_FAILURE_PRIVATE_CANARY_4db8: confidential request"
        recorded_calls = []

        class FailingLog:
            def log_event(self, event_type, payload):
                recorded_calls.append((event_type, payload))
                raise OSError("event store unavailable")

        router = CentralRouter.__new__(CentralRouter)
        router.modules = {ModuleType.LOG: FailingLog()}
        router.stats = {
            "module_errors": defaultdict(int),
            "module_call_count": defaultdict(int),
        }

        results = router._execute_stage([ModuleType.LOG], prompt, {})

        self.assertEqual(recorded_calls, [("ROUTED_REQUEST", {})])
        self.assertEqual(len(results), 1)
        self.assertFalse(results[0].success)
        self.assertEqual(results[0].error, "OSError in module log")
        self.assertEqual(router.stats["module_errors"][ModuleType.LOG], 1)
        self.assertEqual(router.stats["module_call_count"][ModuleType.LOG], 0)
        self.assertNotIn(prompt, repr(recorded_calls))
        self.assertNotIn("LOGGER_FAILURE_PRIVATE_CANARY_4db8", repr(results[0]))


if __name__ == "__main__":
    unittest.main()
