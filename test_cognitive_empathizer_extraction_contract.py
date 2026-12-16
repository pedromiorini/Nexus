"""Contrato move-only para CognitiveEmpathizer e sua fachada legada."""
import ast
import base64
import copy
import hashlib
import importlib
import importlib.util
import inspect
import os
import pickle
from pathlib import Path
import subprocess
import sys
import unittest

import core.constitutional_brain as legacy
from tools.reality_audit import extracted_module_files

ROOT = Path(__file__).resolve().parent
PUBLIC_NAMES = ("CognitiveEmpathizer",)
BASE_CLASS_AST_SHA256 = "db5a99ca997292487562f610cb6d90b46a563cda8a4bc9871b557f2d8ea2373c"
LEGACY_PICKLE = (
    "gASVQwAAAAAAAACMGWNvcmUuY29uc3RpdHV0aW9uYWxfYnJhaW6UjBNDb2duaXRpdmVFbXBhdGhpemVylJOUKYGUfZSMA3RvbZROc2Iu"
)

ISOLATED_IMPORT = r"""
import importlib
import inspect
import sys
class BlockFacade:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "core.constitutional_brain":
            raise ImportError("blocked legacy facade: " + fullname)
        return None
sys.meta_path.insert(0, BlockFacade())
module = importlib.import_module("core.cognitive_empathizer")
assert tuple(module.__all__) == ("CognitiveEmpathizer",)
assert "core.constitutional_brain" not in sys.modules
assert module.CognitiveEmpathizer.__module__ == module.__name__
assert inspect.getmodule(module.CognitiveEmpathizer) is module
print("FACADE_LOADED=" + str("core.constitutional_brain" in sys.modules))
"""


class StubTheoryOfMind:
    def __init__(self, model):
        self.model = model
        self.agent_ids = []

    def get_agent_model(self, agent_id):
        self.agent_ids.append(agent_id)
        return self.model


def _extracted():
    spec = importlib.util.find_spec("core.cognitive_empathizer")
    if spec is None:
        raise AssertionError("core.cognitive_empathizer must be importable")
    return importlib.import_module("core.cognitive_empathizer")


def _normalized_docstring_whitespace(node):
    normalized = copy.deepcopy(node)
    for child in ast.walk(normalized):
        if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and child.body:
            first = child.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                first.value.value = "\n".join(
                    line.rstrip(" \t") for line in first.value.value.split("\n")
                )
    return normalized


def _canonical_ast(node):
    if isinstance(node, ast.AST):
        return (
            type(node).__name__,
            tuple(
                (name, _canonical_ast(value))
                for name, value in ast.iter_fields(node)
                if name != "type_params"
            ),
        )
    if isinstance(node, (list, tuple)):
        return tuple(_canonical_ast(value) for value in node)
    return node


class CognitiveEmpathizerExtractionContractTests(unittest.TestCase):
    def test_reality_audit_discovers_this_standalone_extraction(self):
        discovered = {
            path.relative_to(ROOT).as_posix()
            for path in extracted_module_files(ROOT)
        }
        self.assertIn("core/cognitive_empathizer.py", discovered)

    def test_extracted_module_exports_same_facade_object_and_owns_reflection(self):
        extracted = _extracted()
        self.assertEqual(tuple(extracted.__all__), PUBLIC_NAMES)
        for name in PUBLIC_NAMES:
            with self.subTest(name=name):
                value = getattr(extracted, name)
                self.assertIs(value, getattr(legacy, name))
                self.assertEqual(value.__module__, extracted.__name__)
                self.assertIs(inspect.getmodule(value), extracted)

    def test_extracted_module_imports_without_loading_the_facade(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        result = subprocess.run(
            [sys.executable, "-c", ISOLATED_IMPORT],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
            timeout=60,
        )
        self.assertEqual(
            result.returncode,
            0,
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertIn("FACADE_LOADED=False", result.stdout)

    def test_facade_reexports_instead_of_redefining_the_class(self):
        source = (ROOT / "core" / "constitutional_brain.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        defined_names = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
        self.assertTrue(defined_names.isdisjoint(PUBLIC_NAMES))
        imports = [
            node
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == "core.cognitive_empathizer"
        ]
        self.assertEqual(len(imports), 1)
        self.assertEqual(tuple(alias.name for alias in imports[0].names), PUBLIC_NAMES)
        extracted = _extracted()
        self.assertIs(legacy.CognitiveEmpathizer, extracted.CognitiveEmpathizer)

    def test_class_ast_matches_the_unextracted_base(self):
        source = (ROOT / "core" / "cognitive_empathizer.py").read_text(encoding="utf-8")
        definitions = {
            node.name: node
            for node in ast.parse(source).body
            if isinstance(node, ast.ClassDef) and node.name in PUBLIC_NAMES
        }
        self.assertEqual(set(definitions), set(PUBLIC_NAMES))
        normalized = _normalized_docstring_whitespace(definitions["CognitiveEmpathizer"])
        actual = hashlib.sha256(
            repr(_canonical_ast(normalized)).encode()
        ).hexdigest()
        self.assertEqual(actual, BASE_CLASS_AST_SHA256)

    def test_behavior_characterization_passes_on_the_original_facade(self):
        empathizer = legacy.CognitiveEmpathizer(None)
        self.assertEqual(empathizer.take_perspective("agent-no-tom"), {})
        self.assertEqual(
            empathizer.simulate_agent_thinking("agent-no-tom", "the event"),
            "I'm not sure how agent-no-tom would think about this",
        )

        missing_tom = StubTheoryOfMind(None)
        empathizer = legacy.CognitiveEmpathizer(missing_tom)
        self.assertEqual(empathizer.take_perspective("agent-missing"), {})
        self.assertEqual(missing_tom.agent_ids, ["agent-missing"])
        empty_tom = StubTheoryOfMind({})
        self.assertEqual(legacy.CognitiveEmpathizer(empty_tom).take_perspective("agent-empty"), {})
        self.assertEqual(empty_tom.agent_ids, ["agent-empty"])

        defaults_tom = StubTheoryOfMind({"unrelated": "ignored"})
        defaults = legacy.CognitiveEmpathizer(defaults_tom).take_perspective("agent-defaults")
        self.assertEqual(
            defaults,
            {
                "perspective": {
                    "beliefs": {},
                    "intentions": [],
                    "knowledge": set(),
                    "perspective_summary": "",
                },
                "accuracy": 0.5,
                "understood": True,
            },
        )

        beliefs = {"first belief": True, "second belief": True}
        intentions = ["finish the task"]
        knowledge = {"fact-a", "fact-b"}
        complete_model = {
            "beliefs": beliefs,
            "intentions": intentions,
            "knowledge": knowledge,
            "perspective": "the agent's view",
            "confidence": 0.83,
        }
        tom = StubTheoryOfMind(complete_model)
        empathizer = legacy.CognitiveEmpathizer(tom)
        perspective = empathizer.take_perspective("agent-present")
        self.assertEqual(
            perspective,
            {
                "perspective": {
                    "beliefs": beliefs,
                    "intentions": intentions,
                    "knowledge": knowledge,
                    "perspective_summary": "the agent's view",
                },
                "accuracy": 0.83,
                "understood": True,
            },
        )
        self.assertIs(perspective["perspective"]["beliefs"], beliefs)
        self.assertIs(perspective["perspective"]["intentions"], intentions)
        self.assertIs(perspective["perspective"]["knowledge"], knowledge)
        self.assertEqual(
            empathizer.simulate_agent_thinking("agent-present", "the event"),
            "If I were agent-present, given my belief that first belief, I would think: the event is relevant to my goals",
        )
        self.assertEqual(tom.agent_ids, ["agent-present", "agent-present"])

        no_belief_tom = StubTheoryOfMind({"beliefs": {}, "intentions": ["wait"]})
        self.assertEqual(
            legacy.CognitiveEmpathizer(no_belief_tom).simulate_agent_thinking(
                "agent-no-belief", "the event"
            ),
            "If I were agent-no-belief, I would consider how the event relates to my intentions",
        )

    def test_extracted_behavior_matches_the_legacy_contract(self):
        extracted = _extracted()
        empathizer = extracted.CognitiveEmpathizer(None)
        self.assertEqual(empathizer.take_perspective("agent-no-tom"), {})
        self.assertEqual(
            empathizer.simulate_agent_thinking("agent-no-tom", "the event"),
            "I'm not sure how agent-no-tom would think about this",
        )
        tom = StubTheoryOfMind({"beliefs": {"belief one": 1, "belief two": 2}})
        empathizer = extracted.CognitiveEmpathizer(tom)
        self.assertEqual(
            empathizer.simulate_agent_thinking("agent", "situation"),
            "If I were agent, given my belief that belief one, I would think: situation is relevant to my goals",
        )

    def test_legacy_pickle_fixture_and_new_pickle_round_trip(self):
        old_value = pickle.loads(base64.b64decode(LEGACY_PICKLE))
        self.assertIs(type(old_value), legacy.CognitiveEmpathizer)
        self.assertIsNone(old_value.tom)

        extracted = _extracted()
        self.assertIs(type(old_value), extracted.CognitiveEmpathizer)
        new_value = extracted.CognitiveEmpathizer(None)
        payload = pickle.dumps(new_value, protocol=4)
        self.assertIn(b"core.cognitive_empathizer", payload)
        restored = pickle.loads(payload)
        self.assertIs(type(restored), extracted.CognitiveEmpathizer)
        self.assertIsNone(restored.tom)

    def test_real_empathy_system_keeps_using_the_facade_reexport(self):
        from contextlib import redirect_stdout
        from io import StringIO

        extracted = _extracted()
        tom = StubTheoryOfMind(None)
        with redirect_stdout(StringIO()):
            system = legacy.RealEmpathySystem(theory_of_mind=tom)
        self.assertIs(type(system.cognitive_empathizer), extracted.CognitiveEmpathizer)
        self.assertIs(system.cognitive_empathizer.tom, tom)


if __name__ == "__main__":
    unittest.main()
