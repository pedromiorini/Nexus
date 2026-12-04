"""Contrato conservador de classificação do runner de mutações cognitivas."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest import mock

from tools import cognitivo_mutation as cm
from tools.targeted_mutation import Mutation

TESTS = ("test_mod.py",)


class MutationClassificationContract(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="cm-classification-")
        self.root = Path(self._tmp.name)
        (self.root / "mod.py").write_text(
            "def f():\n    return 1\n\ndef unused():\n    return 1\n",
            encoding="utf-8",
        )
        (self.root / "test_mod.py").write_text(
            "import unittest\nimport mod\n\n"
            "class Contract(unittest.TestCase):\n"
            "    def test_f(self):\n"
            "        self.assertEqual(mod.f(), 1)\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self._tmp.cleanup()

    def mutation(self, name, needle="def f():\n    return 1", replacement="def f():\n    return 2"):
        return Mutation(name, "mod.py", needle, replacement, TESTS)

    def test_extractor_crash_is_not_a_behavioral_kill(self):
        output = (
            'ERROR: test_f (test_mod.Contract.test_f)\n'
            'Traceback (most recent call last):\n'
            '  File "/tmp/repo/tools/cognitivo_eval.py", line 64, in _extract\n'
            '    idx = src.index(_CM_END, idx)\n'
            'ValueError: substring not found\n'
            '----------------------------------------------------------------------\n'
            'Ran 1 test in 0.001s\n\n'
            'FAILED (errors=1)\n'
        )
        with mock.patch.object(cm, "run_tests", return_value=(1, output)) as run:
            result = cm.evaluate_mutation(self.root, self.mutation("extractor-crash"))
        run.assert_called_once()
        self.assertEqual(result["status"], "harness_failure")

    def test_completed_assertion_failure_is_a_kill(self):
        result = cm.evaluate_mutation(self.root, self.mutation("assertion-kill"))
        self.assertNotEqual(result["exit_code"], 0)
        self.assertIn("FAILED (failures=1)", result["output_tail"])
        self.assertEqual(result["status"], "killed")

    def test_completed_success_is_a_survivor(self):
        result = cm.evaluate_mutation(
            self.root,
            self.mutation("survivor", "def unused():\n    return 1", "def unused():\n    return 2"),
        )
        self.assertEqual(result["exit_code"], 0)
        self.assertIn("Ran 1 test", result["output_tail"])
        self.assertIn("OK", result["output_tail"])
        self.assertEqual(result["status"], "survived")

    def test_timeout_is_inconclusive(self):
        with mock.patch.object(cm, "run_tests", return_value=(124, "timeout após 180s")):
            result = cm.evaluate_mutation(self.root, self.mutation("timeout"))
        self.assertEqual((result["status"], result["exit_code"]), ("inconclusive", 124))

    def test_syntax_error_is_inconclusive(self):
        result = cm.evaluate_mutation(
            self.root,
            self.mutation("syntax-error", "def unused():", "def unused(:"),
        )
        self.assertNotEqual(result["exit_code"], 0)
        self.assertIn("SyntaxError", result["output_tail"])
        self.assertEqual(result["status"], "inconclusive")

    def test_mixed_assertion_and_error_output_is_inconclusive(self):
        output = (
            "Traceback (most recent call last):\nValueError: unrelated\n"
            "Ran 2 tests in 0.001s\n\nFAILED (failures=1, errors=1)\n"
        )
        with mock.patch.object(cm, "run_tests", return_value=(1, output)):
            result = cm.evaluate_mutation(self.root, self.mutation("mixed"))
        self.assertEqual(result["status"], "inconclusive")

    def test_completed_assertion_failure_with_skipped_test_is_a_kill(self):
        output = "Ran 2 tests in 0.001s\n\nFAILED (failures=1, skipped=1)\n"
        with mock.patch.object(cm, "run_tests", return_value=(1, output)):
            result = cm.evaluate_mutation(self.root, self.mutation("assertion-and-skip"))
        self.assertEqual(result["exit_code"], 1)
        self.assertIn("FAILED (failures=1, skipped=1)", result["output_tail"])
        self.assertEqual(result["status"], "killed")

    def test_exit_124_with_partial_failed_summary_is_inconclusive(self):
        partial_output = "Ran 1 test in 0.001s\n\nFAILED (failures=1)\n"
        with mock.patch.object(cm, "run_tests", return_value=(124, partial_output)):
            result = cm.evaluate_mutation(self.root, self.mutation("timeout-with-partial-summary"))
        self.assertEqual((result["status"], result["exit_code"]), ("inconclusive", 124))

    def test_failure_summary_rejects_duplicate_malformed_and_unknown_counts(self):
        for fields in ("failures=1, failures=2", "failures=1, skipped=nope", "failures=1, retries=1"):
            with self.subTest(fields=fields):
                output = f"Ran 3 tests in 0.001s\n\nFAILED ({fields})\n"
                self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_non_matching_needle_stays_not_applied(self):
        result = cm.evaluate_mutation(
            self.root,
            self.mutation("not-applied", "needle-absent", "replacement"),
        )
        self.assertEqual((result["status"], result["matches"]), ("not_applied", 0))


if __name__ == "__main__":
    unittest.main()
