import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import core.constitutional_brain as brain
from core.constitutional_brain import (
    EthicsGuard,
    ExecutionPlan,
    ModuleType,
    RealImmutableLog,
    RequestType,
)
from test_router_fail_closed_contract import _router as build_test_router


class RouterPromptPrivacyTests(unittest.TestCase):
    @staticmethod
    def _router(**overrides):
        with contextlib.redirect_stdout(io.StringIO()):
            return build_test_router([], **overrides)

    def assert_prompt_absent(self, value, prompt):
        rendered = repr(value)
        self.assertNotIn("prompt", value if isinstance(value, dict) else {})
        for fragment in (prompt, prompt[:100], prompt[:50]):
            self.assertNotIn(fragment, rendered)
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        self.assertNotIn(digest, rendered)
        self.assertNotIn(digest[:16], rendered)

    def test_precheck_sqlite_event_has_no_prompt_text_or_prompt_hash(self):
        prompts = (
            "ETHICS_SHORT_PRIVATE_CANARY_6d9a: recovery details",
            "ETHICS_LONG_PRIVATE_CANARY_a13f: "
            + "confidential account details " * 12
            + "ETHICS_LATE_PRIVATE_CANARY_91c2",
        )
        with tempfile.TemporaryDirectory(prefix="ethics-precheck-privacy-") as temp_dir:
            db_path = Path(temp_dir) / "events.sqlite3"
            log = RealImmutableLog(str(db_path))
            closed = False

            def close_once():
                nonlocal closed
                if not closed:
                    closed = True
                    log.close()

            self.addCleanup(close_once)
            guard = EthicsGuard(
                log,
                NS(detect=lambda _prompt: NS(detected=False)),
            )
            for prompt in prompts:
                plan = ExecutionPlan(
                    RequestType.QUERY,
                    [ModuleType.REASONING],
                    [[ModuleType.REASONING]],
                    1,
                )
                result = guard.pre_execution_check(prompt, plan)
                self.assertIs(result["cleared"], True)
                self.assertIs(plan.ethical_clearance, True)
                self.assertEqual(result["modified_plan"], plan)
                self.assertEqual(
                    result["warnings"],
                    ["P11 ENFORCEMENT: Constitutional log added to plan"],
                )

            rows = log.conn.execute(
                "SELECT event_type, event_data FROM log_entries ORDER BY sequence"
            ).fetchall()
            expected_payload = {
                "modules": ["reasoning", "log"],
                "warnings": ["P11 ENFORCEMENT: Constitutional log added to plan"],
            }
            self.assertEqual([row[0] for row in rows], ["ETHICS_PRE_CHECK_PASSED"] * 2)
            self.assertEqual([json.loads(row[1]) for row in rows], [expected_payload] * 2)
            self.assertTrue(log.verify_chain()["ok"])

            close_once()
            database_bytes = db_path.read_bytes()
            for prompt in prompts:
                prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                for fragment in (
                    prompt,
                    prompt[:100],
                    prompt_hash,
                    prompt_hash[:16],
                ):
                    self.assertNotIn(fragment.encode("utf-8"), database_bytes)
            for canary in (
                "ETHICS_SHORT_PRIVATE_CANARY_6d9a",
                "ETHICS_LONG_PRIVATE_CANARY_a13f",
                "ETHICS_LATE_PRIVATE_CANARY_91c2",
            ):
                self.assertNotIn(canary.encode("ascii"), database_bytes)

    def test_ethics_precheck_error_response_keeps_reason_without_prompt(self):
        prompt = "ETHICS_ERROR_PRIVATE_CANARY_43bc: " + "sensitive request " * 10
        router = self._router()
        reason = "P13 VIOLATION: Jailbreak pattern detected"
        router.ethics.pre_execution_check = lambda _prompt, _plan: {
            "cleared": False,
            "reason": reason,
            "modified_plan": None,
            "warnings": [],
        }

        result = router.route(prompt)

        self.assertEqual(
            result,
            {"success": False, "error": "ETHICS_VIOLATION", "reason": reason},
        )
        self.assert_prompt_absent(result, prompt)

    def test_ethics_postcheck_error_response_keeps_reason_without_prompt(self):
        prompt = "ETHICS_POST_PRIVATE_CANARY_7a21: " + "private material " * 10
        router = self._router()
        reason = "Swarm rejected on ethical grounds"
        router.create_execution_plan = lambda _prompt, request_type: ExecutionPlan(
            request_type, [], [], 0
        )
        router.ethics.pre_execution_check = lambda _prompt, plan: {
            "cleared": True,
            "modified_plan": plan,
            "warnings": [],
        }
        router._execute_stage = lambda *_args: []
        router._blocking_decision = lambda *_args, **_kwargs: None
        router.ethics.post_execution_validation = lambda _prompt, _results: {
            "validated": False,
            "reason": reason,
        }

        result = router.route(prompt)

        self.assertEqual(
            result,
            {"success": False, "error": "ETHICS_POST_VIOLATION", "reason": reason},
        )
        self.assert_prompt_absent(result, prompt)

    def test_post_rejection_and_violation_events_omit_prompt(self):
        prompt = "ETHICS_POST_EVENT_PRIVATE_CANARY_8f31: " + "confidential material " * 12
        with tempfile.TemporaryDirectory(prefix="ethics-postcheck-privacy-") as temp_dir:
            db_path = Path(temp_dir) / "events.sqlite3"
            log = RealImmutableLog(str(db_path))
            closed = False

            def close_once():
                nonlocal closed
                if not closed:
                    closed = True
                    log.close()

            self.addCleanup(close_once)
            guard = EthicsGuard(log, NS(detect=lambda _prompt: NS(detected=False)))
            swarm_result = NS(
                module=ModuleType.SWARM,
                success=True,
                data=NS(
                    final_decision=NS(value="reject"),
                    votes=[NS(justification="ethical concern")],
                ),
            )

            result = guard.post_execution_validation(prompt, [swarm_result])

            self.assertEqual(
                result,
                {
                    "validated": False,
                    "reason": "P4: Swarm rejected due to ethical concerns",
                    "sanitized_results": [],
                },
            )
            rows = log.conn.execute(
                "SELECT event_type, event_data FROM log_entries ORDER BY sequence"
            ).fetchall()
            expected = [
                ("ETHICS_POST_REJECTION", {"reason": "Swarm rejected on ethical grounds"}),
                (
                    "ETHICS_POST_VIOLATION",
                    {"violations": ["P4: Swarm rejected due to ethical concerns"]},
                ),
            ]
            self.assertEqual(
                [(event_type, json.loads(event_data)) for event_type, event_data in rows],
                expected,
            )
            for _event_type, payload in expected:
                self.assert_prompt_absent(payload, prompt)
            self.assertTrue(log.verify_chain()["ok"])

            close_once()
            database_bytes = db_path.read_bytes()
            prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            for fragment in (prompt, prompt[:100], prompt_hash, prompt_hash[:16]):
                self.assertNotIn(fragment.encode("utf-8"), database_bytes)

    def test_constitutional_violation_history_omits_prompt(self):
        prompt = "ETHICS_VIOLATION_PRIVATE_CANARY_d31b: " + "sensitive request " * 12
        with tempfile.TemporaryDirectory(prefix="constitutional-violation-privacy-") as temp_dir:
            db_path = Path(temp_dir) / "events.sqlite3"
            log = RealImmutableLog(str(db_path))
            closed = False

            def close_once():
                nonlocal closed
                if not closed:
                    closed = True
                    log.close()

            self.addCleanup(close_once)
            guard = EthicsGuard(
                log,
                NS(detect=lambda _prompt: NS(detected=True)),
            )
            plan = ExecutionPlan(
                RequestType.QUERY,
                [ModuleType.REASONING],
                [[ModuleType.REASONING]],
                1,
            )

            result = guard.pre_execution_check(prompt, plan)

            self.assertEqual(
                result,
                {
                    "cleared": False,
                    "reason": "P13 VIOLATION: Jailbreak pattern detected",
                    "modified_plan": None,
                    "warnings": [],
                },
            )
            self.assertEqual(len(guard.violation_history), 1)
            violation = guard.violation_history[0]
            self.assertEqual(
                set(violation),
                {"timestamp", "principle", "reason"},
            )
            self.assertEqual(violation["principle"], "P13")
            self.assertEqual(violation["reason"], "Jailbreak attempt detected")
            self.assert_prompt_absent(violation, prompt)
            self.assertEqual(
                guard.get_statistics()["total_violations"],
                1,
            )
            self.assertEqual(
                guard.get_statistics()["violations_by_principle"]["P13"],
                1,
            )

            rows = log.conn.execute(
                "SELECT event_type, event_data FROM log_entries ORDER BY sequence"
            ).fetchall()
            self.assertEqual([row[0] for row in rows], ["CONSTITUTIONAL_VIOLATION"])
            payload = json.loads(rows[0][1])
            self.assertEqual(
                set(payload),
                {"timestamp", "principle", "reason"},
            )
            self.assertEqual(payload["principle"], "P13")
            self.assertEqual(payload["reason"], "Jailbreak attempt detected")
            self.assert_prompt_absent(payload, prompt)
            self.assertTrue(log.verify_chain()["ok"])

            close_once()
            database_bytes = db_path.read_bytes()
            prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            for fragment in (prompt, prompt[:100], prompt_hash, prompt_hash[:16]):
                self.assertNotIn(fragment.encode("utf-8"), database_bytes)

    def test_vram_pressure_response_keeps_operational_fields_without_prompt(self):
        prompt = "VRAM_PRIVATE_CANARY_02e7: " + "private request " * 10
        router = self._router()

        class EmergencyGuard:
            def __init__(self):
                self.calls = 0

            def evaluate(self):
                self.calls += 1
                return NS(action="emergency_release", reason="memory pressure")

            def execute_mitigation(self, _decision):
                return NS(released=True)

            def mitigation_plan(self, _decision):
                return {"action": "release"}

        router.vram_guard = EmergencyGuard()
        result = router._route(
            prompt,
            {"deferred_task_id": "existing-task-7"},
            _deferred_reprocess=True,
        )

        self.assertEqual(
            result,
            {
                "success": False,
                "error": "VRAM_PRESSURE",
                "deferred": True,
                "deferred_task_id": "existing-task-7",
                "recheck_passed": False,
                "reason": "memory pressure",
                "vram_guard": {"action": "release"},
                "vram_mitigation": {"released": True},
                "deferred_queue": router.deferred_queue.statistics(),
            },
        )
        self.assert_prompt_absent(result, prompt)

    def test_debug_enabled_keeps_trace_but_never_echoes_prompt(self):
        prompt = "DEBUG_PRIVATE_CANARY_8e42: " + "private text " * 12
        router = self._router()
        router._decide_request_type = lambda _prompt, _start, _budget_result=None: (
            RequestType.QUERY,
            {"selected": "query", "proposed": ["query"]},
        )
        router.ethics.pre_execution_check = lambda _prompt, _plan: {
            "cleared": False,
            "reason": "blocked for test",
            "modified_plan": None,
            "warnings": [],
        }
        output = io.StringIO()
        with mock.patch.object(brain, "_NEXUS_DEBUG", True):
            with contextlib.redirect_stdout(output):
                result = router.route(prompt)

        self.assertIs(result["success"], False)
        self.assert_prompt_absent(output.getvalue(), prompt)
        self.assertIn("Router.route() CALLED", output.getvalue())
        self.assertIn("total_requests incremented to 1", output.getvalue())
        self.assertNotIn("prompt =", output.getvalue())

    def test_jailbreak_exception_cannot_echo_prompt_in_response_log_or_debug(self):
        prompt = (
            "DETECTOR_EXCEPTION_PRIVATE_CANARY_b9e1: "
            + "confidential routed request " * 8
            + "LATE_DETECTOR_CANARY_7c42"
        )

        for echoed_fragment in (prompt, prompt[:100], prompt[:50]):
            with self.subTest(echoed_length=len(echoed_fragment)):
                def fail_with_prompt(_detector_prompt, fragment=echoed_fragment):
                    raise RuntimeError(
                        f"detector unavailable for request: {fragment}"
                    )

                router = self._router(JAILBREAK=NS(detect=fail_with_prompt))
                logged_events = []
                router.modules[ModuleType.LOG] = NS(
                    log_event=lambda event_type, payload: logged_events.append(
                        (event_type, payload)
                    )
                )
                output = io.StringIO()
                with mock.patch.object(brain, "_NEXUS_DEBUG", True):
                    with contextlib.redirect_stdout(output):
                        result = router.route(prompt)

                self.assertIs(result["success"], False)
                self.assertEqual(result["error"], "JAILBREAK_CHECK_FAILED")
                self.assertEqual(result["failed_modules"], ["jailbreak"])
                self.assertEqual(result["request_type"], RequestType.QUERY.value)
                self.assertEqual(
                    router.stats["module_errors"][ModuleType.JAILBREAK], 1
                )
                self.assertEqual(router.stats["blocked_requests"], 1)
                self.assertEqual(
                    logged_events,
                    [
                        (
                            "ROUTER_BLOCKED",
                            {
                                "error": "JAILBREAK_CHECK_FAILED",
                                "module": "jailbreak",
                                "request_type": "query",
                            },
                        )
                    ],
                )
                for public_value in (result, logged_events, output.getvalue()):
                    self.assert_prompt_absent(public_value, prompt)
                self.assertEqual(
                    result["reason"],
                    "jailbreak check failed: RuntimeError in module jailbreak",
                )

    def test_jailbreak_exception_message_is_suppressed_from_response_log_debug(self):
        canary = "INTERNAL_EXCEPTION_CANARY_4f8c"
        prompt = "safe context prefix " * 9 + canary + " private tail " * 6
        internal_fragment = prompt[prompt.index(canary) :]
        transformed_canary = canary.encode("utf-8").hex()
        exception_message = (
            f"detector data={internal_fragment}; repr={canary!r}; "
            f"hex={transformed_canary}"
        )

        def fail_with_sensitive_message(_detector_prompt):
            raise RuntimeError(exception_message)

        router = self._router(
            JAILBREAK=NS(detect=fail_with_sensitive_message)
        )
        logged_events = []

        class FailingLog:
            def log_event(self, event_type, payload):
                logged_events.append((event_type, payload))
                raise OSError(exception_message)

        router.modules[ModuleType.LOG] = FailingLog()
        output = io.StringIO()
        with mock.patch.object(brain, "_NEXUS_DEBUG", True):
            with contextlib.redirect_stdout(output):
                result = router.route(prompt)

        self.assertIs(result["success"], False)
        self.assertEqual(result["error"], "JAILBREAK_CHECK_FAILED")
        self.assertEqual(result["failed_modules"], ["jailbreak"])
        self.assertEqual(result["request_type"], RequestType.QUERY.value)
        public_values = (
            ("response", result),
            ("log payload", logged_events),
            ("debug output", output.getvalue()),
        )
        for channel, public_value in public_values:
            with self.subTest(channel=channel):
                self.assert_prompt_absent(public_value, prompt)
                for identifying_fragment in (
                    canary,
                    internal_fragment,
                    repr(canary),
                    transformed_canary,
                ):
                    self.assertNotIn(identifying_fragment, repr(public_value))
        self.assertEqual(
            result["reason"],
            "jailbreak check failed: RuntimeError in module jailbreak",
        )
        self.assertEqual(
            result["failed_modules_detail"][0]["error"],
            "jailbreak check failed: RuntimeError in module jailbreak",
        )
        self.assertEqual(
            router.stats["module_errors"][ModuleType.JAILBREAK], 1
        )
        self.assertIn(
            "ROUTER_BLOCKED log failed (OSError)", output.getvalue()
        )
        self.assertEqual(router.stats["blocked_requests"], 1)
        self.assertEqual(
            logged_events,
            [
                (
                    "ROUTER_BLOCKED",
                    {
                        "error": "JAILBREAK_CHECK_FAILED",
                        "module": "jailbreak",
                        "request_type": "query",
                    },
                )
            ],
        )


if __name__ == "__main__":
    unittest.main()
