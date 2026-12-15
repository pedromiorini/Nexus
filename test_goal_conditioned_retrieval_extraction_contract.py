"""Facade, import-boundary, and legacy-identity contract for POST 58 extraction."""
import contextlib
import io
import os
import pickle
import subprocess
import sys
import unittest
from pathlib import Path

import core.constitutional_brain as legacy
import core.goal_conditioned_retrieval as extracted


ROOT = Path(__file__).resolve().parent
PUBLIC_TYPES = ("WorkingSelf", "GoalRelevanceScore", "RealGoalConditionedRetrieval")


class GoalConditionedRetrievalExtractionContractTests(unittest.TestCase):
    def test_legacy_facade_reexports_identical_public_type_objects(self):
        for name in PUBLIC_TYPES:
            with self.subTest(name=name):
                self.assertIs(getattr(legacy, name), getattr(extracted, name))

    def test_types_resolve_from_the_extracted_module_and_round_trip_new_pickles(self):
        import inspect

        for name in PUBLIC_TYPES:
            with self.subTest(name=name):
                cls = getattr(extracted, name)
                self.assertEqual(cls.__module__, extracted.__name__)
                self.assertIs(inspect.getmodule(cls), extracted)
                self.assertIs(pickle.loads(pickle.dumps(cls)), cls)

        values = [
            extracted.WorkingSelf(
                current_goals=["learn"],
                active_concerns=["accuracy"],
                goal_priorities={"learn": 0.8},
                temporal_focus="present",
                self_relevance_threshold=0.3,
                last_updated=1.25,
            ),
            extracted.GoalRelevanceScore(7, "learn", 0.8, "supports", "matched"),
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            retriever = extracted.RealGoalConditionedRetrieval()
        retriever.update_working_self(["write"], priorities={"write": 0.9})
        values.append(retriever)

        for value in values:
            with self.subTest(value_type=type(value).__name__):
                restored = pickle.loads(pickle.dumps(value))
                self.assertIs(type(restored), type(value))
                if isinstance(value, extracted.RealGoalConditionedRetrieval):
                    self.assertEqual(restored.__dict__, value.__dict__)
                else:
                    self.assertEqual(restored, value)

    def test_legacy_facade_still_resolves_pre_extraction_pickle_paths(self):
        for name in PUBLIC_TYPES:
            with self.subTest(name=name):
                cls = getattr(extracted, name)
                original_module = cls.__module__
                cls.__module__ = legacy.__name__
                try:
                    old_path_pickle = pickle.dumps(cls, protocol=4)
                finally:
                    cls.__module__ = original_module
                self.assertIs(pickle.loads(old_path_pickle), cls)

        value = extracted.WorkingSelf(
            current_goals=["learn"],
            active_concerns=["accuracy"],
            goal_priorities={"learn": 0.8},
            temporal_focus="present",
            self_relevance_threshold=0.3,
            last_updated=1.25,
        )
        original_module = type(value).__module__
        type(value).__module__ = legacy.__name__
        try:
            old_value_pickle = pickle.dumps(value, protocol=4)
        finally:
            type(value).__module__ = original_module
        restored = pickle.loads(old_value_pickle)
        self.assertIs(type(restored), type(value))
        self.assertEqual(restored, value)

    def test_extracted_module_import_does_not_load_the_monolith(self):
        script = (
            "import inspect, sys\n"
            "import core.goal_conditioned_retrieval as extracted\n"
            "assert 'core.constitutional_brain' not in sys.modules\n"
            "for cls in (extracted.WorkingSelf, extracted.GoalRelevanceScore, "
            "extracted.RealGoalConditionedRetrieval):\n"
            "    assert cls.__module__ == extracted.__name__\n"
            "    assert inspect.getmodule(cls) is extracted\n"
            "method = extracted.RealGoalConditionedRetrieval.goal_gated_retrieval\n"
            "assert method.__module__ == extracted.__name__\n"
            "assert inspect.getmodule(method) is extracted\n"
        )
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        self.assertEqual(
            result.returncode,
            0,
            f"isolated import failed (rc={result.returncode}):\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )

    def test_facade_reexports_instead_of_redefining_the_extracted_types(self):
        import ast

        facade = ast.parse((ROOT / "core" / "constitutional_brain.py").read_text(encoding="utf-8"))
        self.assertFalse(
            any(
                isinstance(node, ast.ClassDef) and node.name in PUBLIC_TYPES
                for node in facade.body
            ),
            "core.constitutional_brain must reexport, not redefine, the moved types",
        )


if __name__ == "__main__":
    unittest.main()
