import hashlib
import json
import tempfile
import time
import unittest
from collections import defaultdict
from pathlib import Path

from core.constitutional_brain import (
    CentralRouter,
    ExecutionPlan,
    ModuleType,
    RealImmutableLog,
    RequestType,
)


class RouterBlockedLogPrivacyTests(unittest.TestCase):
    def _router(self, log, total_requests):
        router = CentralRouter.__new__(CentralRouter)
        router.modules = {} if log is None else {ModuleType.LOG: log}
        router.stats = {
            "total_requests": total_requests,
            "total_latency_ms": 0.0,
            "avg_modules_per_request": 0.0,
            "blocked_requests": 0,
            "blocked_by_error": defaultdict(int),
        }
        router._impasses_by_kind = defaultdict(int)
        return router

    @staticmethod
    def _blocked(router, prompt):
        return router._finish_blocked(
            prompt=prompt,
            request_type=RequestType.QUERY,
            blocked={
                "error": "BUDGET_DENIED",
                "module": ModuleType.BUDGET,
                "reason": "resource budget denied",
            },
            plan=ExecutionPlan(RequestType.QUERY, [], [], 0),
            results=[],
            start_time=time.time() - 0.001,
        )

    @staticmethod
    def _expected_response(prompt):
        return {
            "success": False,
            "error": "BUDGET_DENIED",
            "reason": "resource budget denied",
            "degraded": True,
            "failed_modules": ["budget"],
            "failed_modules_detail": [
                {"module": "budget", "error": "resource budget denied"}
            ],
            "request_type": "query",
        }

    def test_short_and_long_blocked_prompts_are_absent_from_sqlite(self):
        prompts = (
            "SHORT_BLOCKED_PRIVATE_CANARY_71d2: recovery phrase",
            "LONG_BLOCKED_PRIVATE_CANARY_83af: "
            + "confidential request material " * 12
            + "LATE_BLOCKED_PRIVATE_CANARY_c140",
        )
        with tempfile.TemporaryDirectory(prefix="router-blocked-privacy-") as temp_dir:
            db_path = Path(temp_dir) / "blocked-events.sqlite3"
            log = RealImmutableLog(str(db_path))
            self.addCleanup(log.close)
            router = self._router(log, total_requests=len(prompts))

            responses = [self._blocked(router, prompt) for prompt in prompts]
            rows = log.conn.execute(
                "SELECT event_type, event_data, content_hash "
                "FROM log_entries ORDER BY sequence"
            ).fetchall()
            self.assertEqual(len(rows), len(prompts))
            self.assertEqual([row[0] for row in rows], ["ROUTER_BLOCKED"] * 2)
            payloads = [json.loads(row[1]) for row in rows]
            expected_payload = {
                "error": "BUDGET_DENIED",
                "module": "budget",
                "request_type": "query",
            }
            self.assertEqual(payloads, [expected_payload, expected_payload])
            self.assertEqual(
                responses,
                [self._expected_response(prompt) for prompt in prompts],
            )
            for response, prompt in zip(responses, prompts):
                self.assertNotIn("prompt", response)
                self.assertNotIn(prompt, repr(response))
                self.assertNotIn(prompt[:100], repr(response))
            self.assertTrue(log.verify_chain()["ok"])
            self.assertEqual(router.stats["total_requests"], 2)
            self.assertEqual(router.stats["blocked_requests"], 2)
            self.assertEqual(dict(router.stats["blocked_by_error"]), {"BUDGET_DENIED": 2})
            self.assertEqual(router.stats["avg_modules_per_request"], 0.0)

            log.close()
            database_bytes = db_path.read_bytes()
            for prompt in prompts:
                prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                self.assertNotIn(prompt.encode("utf-8"), database_bytes)
                self.assertNotIn(prompt[:100].encode("utf-8"), database_bytes)
                self.assertNotIn(prompt_hash.encode("ascii"), database_bytes)
                self.assertNotIn(prompt_hash[:16].encode("ascii"), database_bytes)
            for canary in (
                "SHORT_BLOCKED_PRIVATE_CANARY_71d2",
                "LONG_BLOCKED_PRIVATE_CANARY_83af",
                "LATE_BLOCKED_PRIVATE_CANARY_c140",
            ):
                self.assertNotIn(canary.encode("ascii"), database_bytes)

    def test_missing_or_failing_log_does_not_change_block_or_counters(self):
        prompt = "BLOCKED_RESPONSE_PRIVATE_CANARY_912e: " + "x" * 180
        outcomes = []

        class FailingLog:
            def __init__(self):
                self.calls = []

            def log_event(self, event_type, payload):
                self.calls.append((event_type, payload))
                raise OSError("event store unavailable")

        failing_log = FailingLog()
        for log in (None, failing_log):
            with self.subTest(logger=log is not None):
                router = self._router(log, total_requests=1)
                result = self._blocked(router, prompt)
                outcomes.append(result)
                self.assertEqual(result, self._expected_response(prompt))
                self.assertEqual(router.stats["total_requests"], 1)
                self.assertEqual(router.stats["blocked_requests"], 1)
                self.assertEqual(dict(router.stats["blocked_by_error"]), {"BUDGET_DENIED": 1})
                self.assertEqual(router.stats["avg_modules_per_request"], 0.0)

        self.assertEqual(outcomes[0], outcomes[1])
        self.assertEqual(
            failing_log.calls,
            [
                (
                    "ROUTER_BLOCKED",
                    {
                        "error": "BUDGET_DENIED",
                        "module": "budget",
                        "request_type": "query",
                    },
                )
            ],
        )
        self.assertNotIn("BLOCKED_RESPONSE_PRIVATE_CANARY_912e", repr(failing_log.calls))


if __name__ == "__main__":
    unittest.main()
