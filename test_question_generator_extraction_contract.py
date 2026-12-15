"""Contrato de extração e compatibilidade de Question/QuestionGenerator."""
import ast
import base64
import importlib
import importlib.util
import inspect
import os
import pickle
import subprocess
import sys
import unittest
from dataclasses import fields, is_dataclass
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

import core.constitutional_brain as legacy

ROOT = Path(__file__).resolve().parent
LEGACY_QUESTION_PICKLE = (
    "gASV1gAAAAAAAACMGWNvcmUuY29uc3RpdHV0aW9uYWxfYnJhaW6UjAhRdWVzdGlvbpST"
    "lCmBlH2UKIwLcXVlc3Rpb25faWSUjBNsZWdhY3ktcXVlc3Rpb24tMDAxlIwNcXVlc3Rp"
    "b25fdGV4dJSMFVdoeSBkb2VzIHJhaW4gaGFwcGVuP5SMDXF1ZXN0aW9uX3R5cGWUjAN3"
    "aHmUjAptb3RpdmF0aW9ulEc/4zMzMzMzM4wNa25vd2xlZGdlX2dhcJSMBHJhaW6UjAl0"
    "aW1lc3RhbXCUR0Be4AAAAAAAdWIu"
)


class QuestionGeneratorExtractionContractTests(unittest.TestCase):
    def _extracted(self):
        spec = importlib.util.find_spec("core.question_generator")
        self.assertIsNotNone(spec, "core.question_generator must be importable")
        return importlib.import_module("core.question_generator")

    def test_extracted_module_reexports_exact_legacy_objects_and_owns_reflection(self):
        extracted = self._extracted()
        self.assertEqual(set(extracted.__all__), {"Question", "QuestionGenerator"})
        for name in extracted.__all__:
            with self.subTest(name=name):
                value = getattr(extracted, name)
                self.assertIs(value, getattr(legacy, name))
                self.assertEqual(value.__module__, "core.question_generator")
                self.assertIs(inspect.getmodule(value), extracted)

    def test_extracted_module_imports_without_loading_the_legacy_facade(self):
        script = (
            "import inspect, sys\n"
            "import core.question_generator as extracted\n"
            "assert 'core.constitutional_brain' not in sys.modules\n"
            "assert extracted.Question.__module__ == 'core.question_generator'\n"
            "assert inspect.getmodule(extracted.QuestionGenerator) is extracted\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )

    def test_facade_reexports_instead_of_redefining_the_extracted_classes(self):
        source = (ROOT / "core" / "constitutional_brain.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        defined_names = {
            node.name for node in tree.body if isinstance(node, ast.ClassDef)
        }
        self.assertNotIn("Question", defined_names)
        self.assertNotIn("QuestionGenerator", defined_names)
        extracted = self._extracted()
        self.assertIs(legacy.Question, extracted.Question)
        self.assertIs(legacy.QuestionGenerator, extracted.QuestionGenerator)

    def test_question_dataclass_fields_and_generation_behavior_are_preserved(self):
        self.assertTrue(is_dataclass(legacy.Question))
        self.assertEqual(
            [item.name for item in fields(legacy.Question)],
            [
                "question_id",
                "question_text",
                "question_type",
                "motivation",
                "knowledge_gap",
                "timestamp",
            ],
        )
        generator = legacy.QuestionGenerator()
        self.assertEqual(
            generator.question_types,
            ["what", "why", "how", "when", "where", "who"],
        )
        self.assertEqual(
            generator.question_templates,
            {
                "what": "What is {topic}?",
                "why": "Why does {topic} happen?",
                "how": "How does {topic} work?",
                "when": "When does {topic} occur?",
                "where": "Where can I find {topic}?",
                "who": "Who is related to {topic}?",
            },
        )
        with (
            patch.object(legacy.random, "choices", return_value=["why"]) as choose,
            patch.object(legacy.uuid, "uuid4", return_value=UUID(int=1)),
            patch.object(legacy.time, "time", return_value=123.5),
        ):
            question = generator.generate_question("black holes", motivation=0.37)
        choose.assert_called_once_with(
            ["what", "why", "how", "when", "where", "who"],
            weights=[0.3, 0.3, 0.2, 0.05, 0.05, 0.1],
        )
        self.assertIs(type(question), legacy.Question)
        self.assertEqual(
            (
                question.question_id,
                question.question_text,
                question.question_type,
                question.motivation,
                question.knowledge_gap,
                question.timestamp,
            ),
            (str(UUID(int=1)), "Why does black holes happen?", "why", 0.37, "black holes", 123.5),
        )

    def test_followup_keeps_current_choices_fields_and_ignores_previous_answer(self):
        generator = legacy.QuestionGenerator()
        with (
            patch.object(legacy.random, "choice", return_value="how") as choose,
            patch.object(
                legacy.uuid,
                "uuid4",
                side_effect=[UUID(int=2), UUID(int=3)],
            ),
            patch.object(legacy.time, "time", side_effect=[10.0, 10.0]),
        ):
            first = generator.generate_followup("answer one", "gravity")
            second = generator.generate_followup("completely different answer", "gravity")
        self.assertEqual(choose.call_args_list[0].args, (["why", "how"],))
        self.assertEqual(choose.call_args_list[1].args, (["why", "how"],))
        self.assertEqual(
            (first.question_text, first.question_type, first.motivation, first.knowledge_gap),
            (
                "How does gravity (follow-up) work?",
                "how",
                0.6,
                "deeper understanding of gravity",
            ),
        )
        self.assertEqual(
            (second.question_text, second.question_type, second.motivation, second.knowledge_gap),
            (
                "How does gravity (follow-up) work?",
                "how",
                0.6,
                "deeper understanding of gravity",
            ),
        )
        self.assertEqual((first.timestamp, second.timestamp), (10.0, 10.0))
        self.assertNotEqual(first.question_id, second.question_id)

    def test_pre_extraction_pickle_resolves_through_facade_and_new_pickle_uses_module(self):
        old_value = pickle.loads(base64.b64decode(LEGACY_QUESTION_PICKLE))
        self.assertIs(type(old_value), legacy.Question)
        self.assertEqual(old_value.question_id, "legacy-question-001")
        self.assertEqual(old_value.question_text, "Why does rain happen?")

        extracted = self._extracted()
        new_value = extracted.Question(
            "new-question-001", "What is rain?", "what", 0.7, "rain", 456.0
        )
        payload = pickle.dumps(new_value, protocol=4)
        self.assertIn(b"core.question_generator", payload)
        restored = pickle.loads(payload)
        self.assertIs(type(restored), extracted.Question)
        self.assertEqual(restored, new_value)

    def test_real_curiosity_system_uses_the_reexported_generator_and_records_question(self):
        from contextlib import redirect_stdout
        from io import StringIO

        with redirect_stdout(StringIO()):
            curiosity = legacy.RealCuriositySystem()
        self.assertIs(type(curiosity.question_generator), legacy.QuestionGenerator)
        with (
            patch.object(legacy.random, "choices", return_value=["what"]),
            patch.object(legacy.uuid, "uuid4", return_value=UUID(int=4)),
            patch.object(legacy.time, "time", return_value=789.0),
        ):
            question = curiosity.generate_curious_question("rain")
        self.assertIs(type(question), legacy.Question)
        self.assertEqual(question.motivation, 0.5)
        self.assertEqual(list(curiosity.generated_questions), [question])
        self.assertEqual(curiosity.total_questions_generated, 1)


if __name__ == "__main__":
    unittest.main()
