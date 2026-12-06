"""Regressões do transcript limitado no artefato do gate cognitivo."""
from __future__ import annotations
import hashlib
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock
from tools import cognitivo_mutation as cm
from tools.targeted_mutation import Mutation
MAX_TRANSCRIPT_BYTES = 16_384
class CognitiveMutationLogCaptureContract(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="cm-log-capture-")
        self.root = Path(self._tmp.name)
        self.target = self.root / "mod.py"
        self.target.write_text("def f():\n    return 1\n", encoding="utf-8")
        self.mutation = Mutation(
            "log-capture-contract",
            "mod.py",
            "return 1",
            "return 2",
            ("test_synthetic.py",),
        )
    def tearDown(self):
        self._tmp.cleanup()
    def evaluate_with_output(self, output):
        with (
            mock.patch.object(cm, "run_tests", return_value=(1, output)) as run_tests,
            mock.patch.object(cm, "_classify_test_result", return_value="inconclusive") as classify,
        ):
            result = cm.evaluate_mutation(self.root, self.mutation)
        run_tests.assert_called_once_with(
            self.root, self.mutation.tests, full_output=True
        )
        classify.assert_called_once()
        self.assertEqual(classify.call_args.args[1], output)
        self.assertEqual(result["status"], "inconclusive")
        return result
    def test_report_preserves_useful_traceback_before_legacy_tail(self):
        diagnostic = "UNIQUE_EARLY_TRACEBACK_EVIDENCE: failure at line 17\n"
        output = diagnostic + ("context line\n" * 500) + "Ran 1 test in 0.001s\n\nFAILED (errors=1)\n"
        result = self.evaluate_with_output(output)
        self.assertEqual(result["output_tail"], output[-3000:])
        self.assertNotIn(diagnostic, result["output_tail"])
        capture = result["output_transcript"]
        self.assertEqual(capture["text"], output)
        self.assertTrue(capture["complete"])
        self.assertFalse(capture["truncated"])
        self.assertIn(diagnostic, capture["text"])
        self.assertEqual(capture["utf8_bytes"], len(output.encode("utf-8")))
        self.assertEqual(capture["sha256"], hashlib.sha256(output.encode("utf-8")).hexdigest())
    def test_report_keeps_multiple_events_and_terminal_summaries_in_order(self):
        output = (
            "ERROR: test_first (test_a.Contract.test_first)\n"
            "Traceback (most recent call last):\nValueError: first\n"
            "FAIL: test_second (test_b.Contract.test_second)\n"
            "AssertionError: second\n"
            "ERROR: test_third (test_c.Contract.test_third)\n"
            "RuntimeError: third\n"
            "Ran 3 tests in 0.123s\n\nFAILED (failures=1, errors=2)\n"
        )
        result = self.evaluate_with_output(output)
        capture = result["output_transcript"]
        self.assertTrue(capture["complete"])
        self.assertFalse(capture["truncated"])
        self.assertEqual(capture["text"], output)
        positions = [
            capture["text"].index(marker)
            for marker in (
                "ERROR: test_first",
                "FAIL: test_second",
                "ERROR: test_third",
                "Ran 3 tests",
                "FAILED (failures=1, errors=2)",
            )
        ]
        self.assertEqual(positions, sorted(positions))
    def test_limit_boundary_is_complete_at_limit_and_truncated_one_byte_over(self):
        at_limit = "é" * (MAX_TRANSCRIPT_BYTES // 2)
        complete = self.evaluate_with_output(at_limit)["output_transcript"]
        self.assertEqual(complete["utf8_bytes"], MAX_TRANSCRIPT_BYTES)
        self.assertTrue(complete["complete"])
        self.assertFalse(complete["truncated"])
        self.assertEqual(complete["text"], at_limit)
        one_byte_over = at_limit + "x"
        truncated = self.evaluate_with_output(one_byte_over)["output_transcript"]
        self.assertEqual(truncated["utf8_bytes"], MAX_TRANSCRIPT_BYTES + 1)
        self.assertFalse(truncated["complete"])
        self.assertTrue(truncated["truncated"])
        self.assertLessEqual(len(truncated["text"].encode("utf-8")), MAX_TRANSCRIPT_BYTES)
    def test_over_limit_transcript_is_bounded_and_never_claims_completeness(self):
        output = "START_OF_FULL_TRANSCRIPT\n" + ("é" * 9_000) + "\nEND_OF_FULL_TRANSCRIPT\n"
        encoded = output.encode("utf-8")
        self.assertGreater(len(encoded), MAX_TRANSCRIPT_BYTES)
        result = self.evaluate_with_output(output)
        capture = result["output_transcript"]
        captured_bytes = capture["text"].encode("utf-8")
        self.assertLessEqual(len(captured_bytes), MAX_TRANSCRIPT_BYTES)
        self.assertIn("START_OF_FULL_TRANSCRIPT", capture["text"])
        self.assertIn("END_OF_FULL_TRANSCRIPT", capture["text"])
        marker = re.search(
            r"\n\.\.\.\[TRUNCATED: ([0-9]+) UTF-8 bytes omitted; "
            r"SHA-256 in metadata\]\.\.\.\n",
            capture["text"],
        )
        self.assertIsNotNone(marker)
        prefix = capture["text"][:marker.start()]
        suffix = capture["text"][marker.end():]
        self.assertEqual(
            int(marker.group(1)),
            len(encoded) - len(prefix.encode("utf-8")) - len(suffix.encode("utf-8")),
        )
        self.assertTrue(capture["truncated"])
        self.assertFalse(capture["complete"])
        self.assertEqual(capture["utf8_bytes"], len(encoded))
        self.assertEqual(capture["sha256"], hashlib.sha256(encoded).hexdigest())
        self.assertEqual(capture["text"].encode("utf-8").decode("utf-8"), capture["text"])
