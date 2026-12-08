"""Contrato do retorno integral opcional do runner de mutações."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

from tools import cognitivo_mutation as cm
from tools import targeted_mutation as tm
from tools.targeted_mutation import Mutation

FULL_OUTPUT = (
    "Ran 1 test in 0.001s\n\nFAILED (failures=1)\n" + ("log-after-summary-" * 400)
)
TESTS = ("test_mod.py",)


class TargetedMutationFullOutputContract(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="targeted-full-output-")
        self.root = Path(self._tmp.name)
        (self.root / "mod.py").write_text(
            "def f():\n    return 1\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_default_run_tests_keeps_legacy_tail(self):
        completed = SimpleNamespace(returncode=1, stdout=FULL_OUTPUT)
        with mock.patch.object(tm.subprocess, "run", return_value=completed):
            code, output = tm.run_tests(self.root, TESTS)

        self.assertEqual(code, 1)
        self.assertEqual(output, FULL_OUTPUT[-3000:])
        self.assertEqual(len(output), 3000)

    def test_run_tests_can_return_complete_output_on_request(self):
        completed = SimpleNamespace(returncode=1, stdout=FULL_OUTPUT)
        with mock.patch.object(tm.subprocess, "run", return_value=completed):
            code, output = tm.run_tests(self.root, TESTS, full_output=True)

        self.assertEqual(code, 1)
        self.assertEqual(output, FULL_OUTPUT)
        self.assertGreater(len(output), 3000)

    def test_run_tests_can_disable_inherited_unbuffered_output(self):
        completed = SimpleNamespace(returncode=1, stdout=FULL_OUTPUT)
        with mock.patch.dict(os.environ, {"PYTHONUNBUFFERED": "1"}):
            with mock.patch.object(
                tm.subprocess, "run", return_value=completed
            ) as run:
                tm.run_tests(self.root, TESTS, unbuffered_output=False)

        self.assertNotIn("PYTHONUNBUFFERED", run.call_args.kwargs["env"])

    def test_evaluator_classifies_full_output_but_reports_only_tail(self):
        calls = []

        def fake_run_tests(workdir, tests, *, full_output=False):
            calls.append(full_output)
            output = FULL_OUTPUT if full_output else FULL_OUTPUT[-3000:]
            return 1, output

        mutation = Mutation(
            "long-output-assertion-failure",
            "mod.py",
            "return 1",
            "return 2",
            TESTS,
        )
        with mock.patch.object(cm, "run_tests", side_effect=fake_run_tests):
            result = cm.evaluate_mutation(self.root, mutation)

        self.assertEqual(result["status"], "killed")
        self.assertEqual(calls, [True])
        self.assertEqual(result["output_tail"], FULL_OUTPUT[-3000:])
        self.assertEqual(len(result["output_tail"]), 3000)
        self.assertNotIn("Ran 1 test", result["output_tail"])
        self.assertNotIn("FAILED (failures=1)", result["output_tail"])
        self.assertEqual((self.root / "mod.py").read_text(encoding="utf-8"), "def f():\n    return 1\n")

    def test_evaluator_reports_timeout_as_inconclusive_without_claiming_death(self):
        mutation = Mutation(
            "timeout-is-inconclusive",
            "mod.py",
            "return 1",
            "return 2",
            TESTS,
        )
        timeout = tm.subprocess.TimeoutExpired(
            cmd=["python", "-m", "unittest", *TESTS],
            timeout=tm.TIMEOUT_SECONDS,
        )
        with mock.patch.object(tm.subprocess, "run", side_effect=timeout):
            result = cm.evaluate_mutation(self.root, mutation)

        self.assertEqual(result["status"], "inconclusive")
        self.assertEqual(result["exit_code"], 124)
        self.assertIn("timeout", result["output_tail"])
        self.assertNotIn("mutante considerado morto", result["output_tail"])
        self.assertEqual((self.root / "mod.py").read_text(encoding="utf-8"), "def f():\n    return 1\n")

    def test_cf_reexport_evaluator_disables_inherited_unbuffered_output(self):
        calls = []

        def fake_run_tests(workdir, tests, *, full_output=False, unbuffered_output=None):
            calls.append((full_output, unbuffered_output))
            return 1, "Ran 1 test in 0.001s\n\nFAILED (failures=1)\n"

        mutation = Mutation(
            "cf_monolith_stops_reexporting",
            "mod.py",
            "return 1",
            "return 2",
            TESTS,
        )
        with mock.patch.object(cm, "run_tests", side_effect=fake_run_tests):
            cm.evaluate_mutation(self.root, mutation)

        self.assertEqual(calls, [(True, False)])


if __name__ == "__main__":
    unittest.main()
