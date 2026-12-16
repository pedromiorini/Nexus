"""Contrato move-only para o sistema emocional e sua fachada legada."""
import ast
import base64
import contextlib
import copy
import hashlib
import importlib
import importlib.util
import inspect
import io
import math
import os
import pickle
import subprocess
import sys
import unittest
from dataclasses import fields
from enum import Enum
from pathlib import Path
from unittest.mock import patch

import core.constitutional_brain as legacy

ROOT = Path(__file__).resolve().parent
PUBLIC_NAMES = (
    "EmotionType",
    "EmotionalState",
    "EmotionalTrigger",
    "EmotionTransition",
    "EmotionRecognizer",
    "EmotionPredictor",
    "RealEmotionSystem",
)
BASE_CLASS_AST_SHA256 = {
    "EmotionType": "b138453cd8c96d7b9fc7f61abd4db5c4c89bee1a1ba0281dc04d504f686a8b55",
    "EmotionalState": "7db8669bbc51fa8587769ca224d16f9212a7c081bb1a5b45f61fe487cb5f3711",
    "EmotionalTrigger": "7599124fde84b111a1bca1a09ce6c7ad0229cbae5f31137cbcec3bf25a12ac33",
    "EmotionTransition": "f7adbec2a255fe81506ed7eef87f459e0ab23acd23a94a44a33d076e5a7c7a14",
    "EmotionRecognizer": "6e65d250f9ac55eaf2364f04462df819896c887edbf6c1b36d13c0bc9342f7eb",
    "EmotionPredictor": "2f625af1a4c62bfa23d2870ea0f001dea525bc4d94a3274410dd02cbaab41c6e",
    "RealEmotionSystem": "ab2a40fec1b817ddce0c7d0a782d7eb4b852154b6f98daa19c203a30e063847a",
}
LEGACY_STATE_PICKLE = (
    'gASVLwEAAAAAAACMGWNvcmUuY29uc3RpdHV0aW9uYWxfYnJhaW6UjA5FbW90aW9uYWxTdGF0ZZSTlCmBlH2UKIwIYWdlbnRf'
    'aWSUjAxsZWdhY3ktYWdlbnSUjAhwbGVhc3VyZZRHP9AAAAAAAACMB2Fyb3VzYWyUR7/gAAAAAAAAjAlkb21pbmFuY2WURz+5'
    'mZmZmZmajAhlbW90aW9uc5R9lChoAIwLRW1vdGlvblR5cGWUk5SMA2pveZSFlFKURz/mZmZmZmZmaA2MBXRydXN0lIWUUpRH'
    'P8mZmZmZmZp1jA9wcmltYXJ5X2Vtb3Rpb26UaBCMCWludGVuc2l0eZRHP+ZmZmZmZmaMCXN0YWJpbGl0eZRHP+mZmZmZmZqM'
    'DGxhc3RfdXBkYXRlZJRHQF7gAAAAAAB1Yi4='
)
ISOLATED_IMPORT = r"""
import importlib
import inspect
import sys

class BlockLegacyAndOptional:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "core.constitutional_brain" or fullname.split(".")[0] in {"numpy", "vita"}:
            raise ImportError("blocked dependency: " + fullname)
        return None

sys.meta_path.insert(0, BlockLegacyAndOptional())
module = importlib.import_module("core.emotion_system")
assert tuple(module.__all__) == (
    "EmotionType", "EmotionalState", "EmotionalTrigger", "EmotionTransition",
    "EmotionRecognizer", "EmotionPredictor", "RealEmotionSystem",
)
assert "core.constitutional_brain" not in sys.modules
assert inspect.getmodule(module.RealEmotionSystem) is module
leaked = sorted(name for name in sys.modules if name.split(".")[0] in {"numpy", "vita"})
print("LEAKED=" + ",".join(leaked))
"""


def _extracted():
    spec = importlib.util.find_spec("core.emotion_system")
    if spec is None:
        raise AssertionError("core.emotion_system must be importable")
    return importlib.import_module("core.emotion_system")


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


def _synthetic_pickle_values(module):
    state = module.EmotionalState(
        "pickle-agent", 0.1, -0.2, 0.3,
        {module.EmotionType.JOY: 0.6}, module.EmotionType.JOY, 0.6, 0.9, 10.0,
    )
    trigger = module.EmotionalTrigger(
        "success", 0.4, 0.2, "pickle-agent", {"source": "synthetic"}, 10.0
    )
    transition = module.EmotionTransition(
        "pickle-agent", module.EmotionType.TRUST, module.EmotionType.JOY,
        "success", 0.8, 10.0,
    )
    with contextlib.redirect_stdout(io.StringIO()):
        system = module.RealEmotionSystem()
    return {
        "EmotionType": module.EmotionType.JOY,
        "EmotionalState": state,
        "EmotionalTrigger": trigger,
        "EmotionTransition": transition,
        "EmotionRecognizer": module.EmotionRecognizer(),
        "EmotionPredictor": module.EmotionPredictor(),
        "RealEmotionSystem": system,
    }


class EmotionSystemExtractionContractTests(unittest.TestCase):
    def test_extracted_module_exports_exact_legacy_objects_and_owns_reflection(self):
        extracted = _extracted()
        self.assertEqual(tuple(extracted.__all__), PUBLIC_NAMES)
        for name in PUBLIC_NAMES:
            with self.subTest(name=name):
                value = getattr(extracted, name)
                self.assertIs(value, getattr(legacy, name))
                self.assertEqual(value.__module__, "core.emotion_system")
                self.assertIs(inspect.getmodule(value), extracted)

    def test_extracted_module_imports_without_facade_numpy_or_vita(self):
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
        self.assertEqual(result.returncode, 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")
        self.assertIn("LEAKED=\n", result.stdout)

    def test_legacy_facade_reexports_instead_of_redefining_emotion_types(self):
        source = (ROOT / "core" / "constitutional_brain.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        defined_names = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
        self.assertTrue(defined_names.isdisjoint(PUBLIC_NAMES))
        imports = [
            node for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == "core.emotion_system"
        ]
        self.assertEqual(len(imports), 1)
        self.assertEqual(tuple(alias.name for alias in imports[0].names), PUBLIC_NAMES)
        extracted = _extracted()
        for name in PUBLIC_NAMES:
            self.assertIs(getattr(legacy, name), getattr(extracted, name))
        self.assertTrue(issubclass(legacy.RequestType, Enum))
        self.assertTrue(issubclass(legacy.ModuleType, Enum))

    def test_moved_class_ast_matches_base_after_canonical_normalization(self):
        source = (ROOT / "core" / "emotion_system.py").read_text(encoding="utf-8")
        definitions = {
            node.name: node
            for node in ast.parse(source).body
            if isinstance(node, ast.ClassDef) and node.name in BASE_CLASS_AST_SHA256
        }
        self.assertEqual(set(definitions), set(BASE_CLASS_AST_SHA256))
        for name, expected in BASE_CLASS_AST_SHA256.items():
            with self.subTest(name=name):
                normalized = _normalized_docstring_whitespace(definitions[name])
                actual = hashlib.sha256(
                    repr(_canonical_ast(normalized)).encode()
                ).hexdigest()
                self.assertEqual(actual, expected)

    def test_enum_and_dataclass_fields_keep_the_legacy_contract(self):
        extracted = _extracted()
        self.assertEqual(
            tuple(member.value for member in extracted.EmotionType),
            ("joy", "trust", "fear", "surprise", "sadness", "disgust", "anger", "anticipation"),
        )
        expected_fields = {
            "EmotionalState": (
                "agent_id", "pleasure", "arousal", "dominance", "emotions",
                "primary_emotion", "intensity", "stability", "last_updated",
            ),
            "EmotionalTrigger": ("event_type", "intensity", "valence", "agent_id", "context", "timestamp"),
            "EmotionTransition": ("agent_id", "from_emotion", "to_emotion", "trigger", "confidence", "timestamp"),
        }
        for name, expected in expected_fields.items():
            with self.subTest(name=name):
                self.assertEqual(tuple(field.name for field in fields(getattr(extracted, name))), expected)

    def test_recognition_and_pad_conversion_preserve_existing_heuristics(self):
        extracted = _extracted()
        recognizer = extracted.EmotionRecognizer()
        result = recognizer.recognize_from_action(
            "celebrate", "happy scared", {"failure": True, "threat": True, "unexpected": True}
        )
        self.assertEqual(
            result,
            {
                extracted.EmotionType.JOY: 0.9,
                extracted.EmotionType.FEAR: 0.8,
                extracted.EmotionType.SADNESS: 0.6,
                extracted.EmotionType.SURPRISE: 0.7,
            },
        )
        self.assertEqual(recognizer.recognize_from_action("unmapped", "", {}), {})
        self.assertEqual(recognizer.emotions_to_pad({}), (0.0, 0.0, 0.0))
        self.assertEqual(
            recognizer.emotions_to_pad({extracted.EmotionType.JOY: 1.0}),
            (0.8, 0.4, 0.5),
        )

    def test_prediction_preserves_decay_trigger_stability_and_input_state(self):
        extracted = _extracted()
        current = extracted.EmotionalState(
            agent_id="agent-a",
            pleasure=0.1,
            arousal=-0.2,
            dominance=0.3,
            emotions={extracted.EmotionType.JOY: 0.4, extracted.EmotionType.TRUST: 0.5},
            primary_emotion=extracted.EmotionType.TRUST,
            intensity=0.5,
            stability=0.9,
            last_updated=10.0,
        )
        original_emotions = dict(current.emotions)
        trigger = extracted.EmotionalTrigger("success", 0.4, 0.2, "agent-a", {}, 10.0)
        predictor = extracted.EmotionPredictor()
        with patch.object(extracted.time, "time", return_value=123.0):
            predicted = predictor.predict_next_state(current, trigger, time_elapsed=2.0)
        decay = math.exp(-0.2)
        expected_emotions = {
            extracted.EmotionType.JOY: 0.4 * decay + 0.2,
            extracted.EmotionType.TRUST: 0.5 * decay,
        }
        self.assertAlmostEqual(predicted.pleasure, 0.1 * decay + 0.06)
        self.assertAlmostEqual(predicted.arousal, -0.2 * decay + 0.16)
        self.assertAlmostEqual(predicted.dominance, 0.3 * decay)
        for emotion, expected in expected_emotions.items():
            self.assertAlmostEqual(predicted.emotions[emotion], expected)
        self.assertIs(predicted.primary_emotion, extracted.EmotionType.JOY)
        self.assertAlmostEqual(predicted.intensity, expected_emotions[extracted.EmotionType.JOY])
        emotion_diff = sum(
            abs(predicted.emotions.get(emotion, 0) - current.emotions.get(emotion, 0))
            for emotion in extracted.EmotionType
        )
        self.assertAlmostEqual(predicted.stability, 1.0 - min(1.0, emotion_diff / 2.0))
        self.assertEqual(predicted.last_updated, 123.0)
        self.assertEqual(current.emotions, original_emotions)
        self.assertEqual(predictor.predict_transition(extracted.EmotionType.FEAR, {}), [(extracted.EmotionType.ANGER, 0.6)])
        self.assertEqual(predictor.predict_transition(extracted.EmotionType.DISGUST, {}), [])

    def test_emotion_system_remains_compatible_with_empathy_and_memory_weighting(self):
        extracted = _extracted()
        with contextlib.redirect_stdout(io := __import__("io").StringIO()):
            system = extracted.RealEmotionSystem()
            empathy = legacy.RealEmpathySystem(emotion_system=system)
            memory_weighting = legacy.RealEmotionalMemoryWeighting(emotion_system=system)
        self.assertEqual(io.getvalue().count("initialized"), 3)
        with patch.object(extracted.time, "time", return_value=100.0):
            system.register_agent("agent", extracted.EmotionType.TRUST)
            system.register_agent("self", extracted.EmotionType.TRUST)
            state = system.recognize_emotion("agent", "warn", "worried", {})
            self.assertIs(type(state), extracted.EmotionalState)
            self.assertIs(state.primary_emotion, extracted.EmotionType.FEAR)
            self.assertEqual((system.total_recognitions, system.total_transitions), (1, 1))
            empathic_state = empathy.empathize_with("agent")
            self.assertIs(empathic_state.resonant_emotion, extracted.EmotionType.FEAR)
            response = empathy.generate_empathic_response("agent")
            self.assertEqual(response.response_type, "help")
            mirrored = empathy.affective_empathizer.mirror_emotion("agent")
            self.assertIs(type(mirrored), extracted.EmotionalState)
            self.assertIs(system.get_emotional_state("self"), mirrored)
            weight = memory_weighting.tag_memory_emotionally(
                7, {"agent_id": "agent", "valence": 0.2, "arousal": 0.1}
            )
        self.assertEqual((weight.valence, weight.arousal), (-0.42, 0.42))
        self.assertEqual(memory_weighting.get_emotional_profile(7)["has_emotional_weight"], True)

    def test_legacy_and_new_pickle_paths_cover_all_seven_symbols(self):
        extracted = _extracted()
        # This static payload is the historical pre-extraction fixture; it covers
        # EmotionalState and its nested EmotionType reference.
        legacy_value = pickle.loads(base64.b64decode(LEGACY_STATE_PICKLE))
        self.assertIs(type(legacy_value), legacy.EmotionalState)
        self.assertIs(legacy_value.primary_emotion, extracted.EmotionType.JOY)
        self.assertEqual(legacy_value.agent_id, "legacy-agent")
        self.assertEqual(legacy_value.emotions[extracted.EmotionType.TRUST], 0.2)

        values = _synthetic_pickle_values(extracted)
        # For the six symbols without a historical payload, synthesize old-path
        # pickles by temporarily assigning every public class its facade module.
        for name, value in values.items():
            if name == "EmotionalState":
                continue
            with self.subTest(legacy_symbol=name):
                with contextlib.ExitStack() as stack:
                    for symbol in PUBLIC_NAMES:
                        stack.enter_context(
                            patch.object(getattr(extracted, symbol), "__module__", legacy.__name__)
                        )
                    payload = pickle.dumps(value, protocol=4)
                self.assertIn(b"core.constitutional_brain", payload)
                self.assertIn(name.encode(), payload)
                restored = pickle.loads(payload)
                self.assertIs(type(restored), getattr(legacy, name))
                if name == "RealEmotionSystem":
                    self.assertIs(type(restored.recognizer), legacy.EmotionRecognizer)
                    self.assertIs(type(restored.predictor), legacy.EmotionPredictor)

        # New-path round trips cover every public symbol, including EmotionalState.
        for name, value in values.items():
            with self.subTest(new_symbol=name):
                payload = pickle.dumps(value, protocol=4)
                self.assertIn(b"core.emotion_system", payload)
                restored = pickle.loads(payload)
                self.assertIs(type(restored), getattr(extracted, name))

    def test_legacy_behavior_characterization(self):
        recognizer = legacy.EmotionRecognizer()
        result = recognizer.recognize_from_action(
            "celebrate", "happy scared", {"failure": True, "threat": True, "unexpected": True}
        )
        self.assertEqual(
            result,
            {
                legacy.EmotionType.JOY: 0.9,
                legacy.EmotionType.FEAR: 0.8,
                legacy.EmotionType.SADNESS: 0.6,
                legacy.EmotionType.SURPRISE: 0.7,
            },
        )
        with contextlib.redirect_stdout(__import__("io").StringIO()):
            system = legacy.RealEmotionSystem()
        self.assertIsNone(system.get_emotional_state("missing"))
        self.assertEqual(system.get_emotional_distance("missing", "also-missing"), 0.0)


if __name__ == "__main__":
    unittest.main()
