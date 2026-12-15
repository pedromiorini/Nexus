"""Contrato de extração e compatibilidade do processamento discursivo."""
import ast
import base64
from dataclasses import fields, is_dataclass
import importlib
import importlib.util
import inspect
import os
import pickle
from pathlib import Path
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
from uuid import UUID

import core.constitutional_brain as legacy

ROOT = Path(__file__).resolve().parent
PUBLIC_NAMES = ("DiscourseStructure", "DiscourseProcessor")
LEGACY_DISCOURSE_PICKLE = (
    "gASV5AAAAAAAAACMGWNvcmUuY29uc3RpdHV0aW9uYWxfYnJhaW6UjBJEaXNjb3Vyc2VTdHJ1Y3R1cmWUk5QpgZR9l"
    "CiMDGRpc2NvdXJzZV9pZJSMEGxlZ2FjeS1kaXNjb3Vyc2WUjAhzZWdtZW50c5RdlCiMCUEgY2F0IHNhdJSMCUEg"
    "Y2F0IHJhbpRljAlyZWxhdGlvbnOUXZSMBXNlZ18wlIwLZWxhYm9yYXRpb26UjAVzZWdfMZSHlGGMD2NvaGVyZW5j"
    "ZV9zY29yZZRHP+gAAAAAAACMCXRpbWVzdGFtcJRHQF7gAAAAAAB1Yi4="
)


class DiscourseProcessorExtractionContractTests(unittest.TestCase):
    def _extracted(self):
        spec = importlib.util.find_spec("core.discourse_processor")
        self.assertIsNotNone(spec, "core.discourse_processor must be importable")
        return importlib.import_module("core.discourse_processor")

    def test_facade_reexports_exact_objects_with_extracted_reflection(self):
        extracted = self._extracted()
        self.assertEqual(set(extracted.__all__), set(PUBLIC_NAMES))
        for name in PUBLIC_NAMES:
            with self.subTest(name=name):
                value = getattr(extracted, name)
                self.assertIs(value, getattr(legacy, name))
                self.assertEqual(value.__module__, extracted.__name__)
                self.assertIs(inspect.getmodule(value), extracted)

    def test_extracted_module_imports_without_loading_the_legacy_facade(self):
        script = (
            "import inspect, sys\n"
            "import core.discourse_processor as extracted\n"
            "assert 'core.constitutional_brain' not in sys.modules\n"
            "assert extracted.DiscourseStructure.__module__ == extracted.__name__\n"
            "assert inspect.getmodule(extracted.DiscourseProcessor) is extracted\n"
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
        self.assertNotIn("DiscourseStructure", defined_names)
        self.assertNotIn("DiscourseProcessor", defined_names)
        extracted = self._extracted()
        self.assertIs(legacy.DiscourseStructure, extracted.DiscourseStructure)
        self.assertIs(legacy.DiscourseProcessor, extracted.DiscourseProcessor)

    def test_structure_fields_and_legacy_pickle_are_preserved(self):
        self.assertTrue(is_dataclass(legacy.DiscourseStructure))
        self.assertEqual(
            [item.name for item in fields(legacy.DiscourseStructure)],
            ["discourse_id", "segments", "relations", "coherence_score", "timestamp"],
        )
        old_value = pickle.loads(base64.b64decode(LEGACY_DISCOURSE_PICKLE))
        self.assertIs(type(old_value), legacy.DiscourseStructure)
        self.assertEqual(
            (
                old_value.discourse_id,
                old_value.segments,
                old_value.relations,
                old_value.coherence_score,
                old_value.timestamp,
            ),
            (
                "legacy-discourse",
                ["A cat sat", "A cat ran"],
                [("seg_0", "elaboration", "seg_1")],
                0.75,
                123.5,
            ),
        )

    def test_new_pickles_use_the_extracted_module_and_round_trip(self):
        extracted = self._extracted()
        value = extracted.DiscourseStructure(
            "new-discourse", ["one", "two"], [("seg_0", "contrast", "seg_1")], 0.5, 456.0
        )
        payload = pickle.dumps(value, protocol=4)
        self.assertIn(b"core.discourse_processor", payload)
        restored = pickle.loads(payload)
        self.assertIs(type(restored), extracted.DiscourseStructure)
        self.assertEqual(restored, value)

    def test_relation_markers_keep_order_substring_behavior_and_default(self):
        processor = legacy.DiscourseProcessor()
        self.assertEqual(
            processor.discourse_relations,
            ["elaboration", "contrast", "cause", "result", "condition", "sequence", "background", "evaluation"],
        )
        examples = (
            ("but second", "contrast"),
            ("because second", "cause"),
            ("therefore second", "result"),
            ("if second", "condition"),
            ("then second", "sequence"),
            ("also second", "result"),  # Existing substring match: "also" contains "so".
            ("plain second", "elaboration"),
            ("however because then", "contrast"),  # First matching marker group wins.
        )
        for second, expected in examples:
            with self.subTest(second=second):
                self.assertEqual(processor._identify_relation("first", second), expected)

    def test_process_discourse_preserves_ids_relations_scores_and_empty_boundaries(self):
        processor = legacy.DiscourseProcessor()
        with (
            patch.object(legacy.uuid, "uuid4", return_value=UUID(int=7)),
            patch.object(legacy.time, "time", return_value=123.5),
        ):
            segments = ["A cat sat", "A cat ran"]
            result = processor.process_discourse(segments)
            empty = processor.process_discourse([])
            singleton = processor.process_discourse(["only one"])

        self.assertIs(type(result), legacy.DiscourseStructure)
        self.assertEqual(result.discourse_id, str(UUID(int=7)))
        self.assertIs(result.segments, segments)
        self.assertEqual(result.relations, [("seg_0", "elaboration", "seg_1")])
        self.assertEqual(result.coherence_score, 0.75)
        self.assertEqual(result.timestamp, 123.5)
        self.assertEqual((empty.segments, empty.relations, empty.coherence_score), ([], [], 0.0))
        self.assertEqual((singleton.segments, singleton.relations, singleton.coherence_score), (["only one"], [], 0.0))

    def test_real_language_understanding_system_keeps_using_the_reexported_processor(self):
        with redirect_stdout(StringIO()):
            system = legacy.RealLanguageUnderstandingSystem()
        self.assertIs(type(system.discourse_processor), legacy.DiscourseProcessor)
        with (
            patch.object(legacy.uuid, "uuid4", return_value=UUID(int=9)),
            patch.object(legacy.time, "time", return_value=789.0),
        ):
            result = system.process_discourse(["A cat sat", "A cat ran"])
        self.assertIs(type(result), legacy.DiscourseStructure)
        self.assertEqual(result.coherence_score, 0.75)
        self.assertEqual(system.get_conversation_coherence(["A cat sat", "A cat ran"]), 0.75)
        self.assertEqual(system.get_conversation_coherence(["one"]), 1.0)


if __name__ == "__main__":
    unittest.main()
