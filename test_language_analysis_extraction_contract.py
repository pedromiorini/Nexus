"""Contrato de extração e compatibilidade da análise linguística."""
import ast
import base64
import copy
from dataclasses import fields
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
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import core.constitutional_brain as legacy

ROOT = Path(__file__).resolve().parent
PUBLIC_NAMES = (
    "LanguageAnalysis",
    "IntentRecognition",
    "SemanticParser",
    "PragmaticsAnalyzer",
)
LEGACY_LANGUAGE_ANALYSIS_PICKLE = (
    "gASVOgEAAAAAAACMGWNvcmUuY29uc3RpdHV0aW9uYWxfYnJhaW6UjBBMYW5ndWFnZUFuYWx5c2lzlJOUKYGUfZQojAR0ZXh0lIwP"
    "bGVnYWN5LWxhbmd1YWdllIwSc2VtYW50aWNfc3RydWN0dXJllH2UjAlwcmVkaWNhdGWUjAV0aGlua5RzjBJwcmFnbWF0aWNfZmVhdHVyZXOUfZSM"
    "CnNwZWVjaF9hY3SUjAlhc3NlcnRpdmWUc4wTZGlzY291cnNlX3JlbGF0aW9uc5RdlIwGbGVnYWN5lGGMBmludGVudJSMBmluZm9ybZSMC3NwZWVjaF9hY3RzlF2UaA5hjAxpbXBsaWNhdHVyZXOUXZSMA29sZJRhjApjb25maWRlbmNllEc/5AAAAAAAAIwJdGltZXN0YW1wlEdAXuAAAAAAAHViLg=="
)
LEGACY_INTENT_RECOGNITION_PICKLE = (
    "gASVvQAAAAAAAACMGWNvcmUuY29uc3RpdHV0aW9uYWxfYnJhaW6UjBFJbnRlbnRSZWNvZ25pdGlvbpSTlCmBlH2UKIwJaW50ZW50X2lklIwN"
    "bGVnYWN5LWludGVudJSMC2ludGVudF90eXBllIwHcmVxdWVzdJSMCmNvbmZpZGVuY2WURz/oAAAAAAAAjApwYXJhbWV0ZXJzlH2UjAZzb3VyY2WUjAdmaXh0dXJllHOMCXRpbWVzdGFtcJRHQHyEAAAAAAB1Yi4="
)
BASE_AST_SHA256 = {
    "LanguageAnalysis": "47616037e610637c12ad37c80f2d2ec6d15a127c847f056d5dc9e60c31c32512",
    "IntentRecognition": "d2ea2854ed98036d2187eebbc16d4dcf8e8b2ed4bb6270be1363830a7f15732b",
    "SemanticParser": "70503d7928d4868921bfb2bcf4eb69e72c72029d812f48b3de77cbc8f51951af",
    "PragmaticsAnalyzer": "eb58c62893e9a124a8a36f41c1cbedc25646c1b07edba35a8774bdea9446af6e",
    "RealLanguageUnderstandingSystem": "3e7650a53edb6a146c9afcbe2160183542e2f50d4b84b6d91a8166e503738036",
}


def _normalize_docstring_whitespace(node):
    normalized = copy.deepcopy(node)
    for child in ast.walk(normalized):
        if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if not child.body:
                continue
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


class LanguageAnalysisExtractionContractTests(unittest.TestCase):
    def _extracted(self):
        spec = importlib.util.find_spec("core.language_analysis")
        self.assertIsNotNone(spec, "core.language_analysis must be importable")
        return importlib.import_module("core.language_analysis")

    def test_facade_reexports_the_exact_public_objects(self):
        extracted = self._extracted()
        self.assertEqual(tuple(extracted.__all__), PUBLIC_NAMES)
        for name in PUBLIC_NAMES:
            with self.subTest(name=name):
                value = getattr(extracted, name)
                self.assertIs(value, getattr(legacy, name))
                self.assertEqual(value.__module__, extracted.__name__)
                self.assertIs(inspect.getmodule(value), extracted)

    def test_extracted_module_imports_without_loading_the_legacy_facade(self):
        script = (
            "import inspect, sys\n"
            "import core.language_analysis as extracted\n"
            "assert 'core.constitutional_brain' not in sys.modules\n"
            "assert tuple(extracted.__all__) == " + repr(PUBLIC_NAMES) + "\n"
            "assert extracted.SemanticParser.__module__ == extracted.__name__\n"
            "assert inspect.getmodule(extracted.PragmaticsAnalyzer) is extracted\n"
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

    def test_facade_reexports_instead_of_redefining_the_extracted_types(self):
        facade_source = (ROOT / "core" / "constitutional_brain.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(facade_source)
        class_names = {
            node.name for node in tree.body if isinstance(node, ast.ClassDef)
        }
        self.assertTrue(class_names.isdisjoint(PUBLIC_NAMES))
        self.assertTrue(
            any(
                isinstance(node, ast.ImportFrom)
                and node.module == "core.language_analysis"
                and tuple(alias.name for alias in node.names) == PUBLIC_NAMES
                for node in tree.body
            )
        )

    def test_dataclass_field_order_is_unchanged(self):
        extracted = self._extracted()
        expected = {
            "LanguageAnalysis": (
                "text",
                "semantic_structure",
                "pragmatic_features",
                "discourse_relations",
                "intent",
                "speech_acts",
                "implicatures",
                "confidence",
                "timestamp",
            ),
            "IntentRecognition": (
                "intent_id",
                "intent_type",
                "confidence",
                "parameters",
                "timestamp",
            ),
        }
        for name, field_names in expected.items():
            with self.subTest(name=name):
                self.assertEqual(
                    tuple(field.name for field in fields(getattr(extracted, name))),
                    field_names,
                )

    def test_existing_class_bodies_match_the_base_ast(self):
        extracted_source = (ROOT / "core" / "language_analysis.py").read_text(
            encoding="utf-8"
        )
        facade_source = (ROOT / "core" / "constitutional_brain.py").read_text(
            encoding="utf-8"
        )
        definitions = {}
        for source in (extracted_source, facade_source):
            for node in ast.parse(source).body:
                if isinstance(node, ast.ClassDef) and node.name in BASE_AST_SHA256:
                    definitions[node.name] = node
        self.assertEqual(set(definitions), set(BASE_AST_SHA256))
        for name, expected_sha256 in BASE_AST_SHA256.items():
            with self.subTest(name=name):
                actual_sha256 = hashlib.sha256(
                    repr(
                        _canonical_ast(
                            _normalize_docstring_whitespace(definitions[name])
                        )
                    ).encode()
                ).hexdigest()
                self.assertEqual(actual_sha256, expected_sha256)

    def test_legacy_pickles_still_load_through_the_facade(self):
        language = pickle.loads(base64.b64decode(LEGACY_LANGUAGE_ANALYSIS_PICKLE))
        intent = pickle.loads(base64.b64decode(LEGACY_INTENT_RECOGNITION_PICKLE))
        self.assertIs(type(language), legacy.LanguageAnalysis)
        self.assertEqual(language.text, "legacy-language")
        self.assertEqual(language.semantic_structure, {"predicate": "think"})
        self.assertEqual(language.discourse_relations, ["legacy"])
        self.assertEqual(language.timestamp, 123.5)
        self.assertIs(type(intent), legacy.IntentRecognition)
        self.assertEqual(intent.intent_id, "legacy-intent")
        self.assertEqual(intent.parameters, {"source": "fixture"})
        self.assertEqual(intent.timestamp, 456.25)

    def test_new_pickles_use_the_extracted_module(self):
        extracted = self._extracted()
        value = extracted.LanguageAnalysis(
            text="new", semantic_structure={"predicate": "think"},
            pragmatic_features={"speech_act": "assertive"},
            discourse_relations=[], intent="inform", speech_acts=["assertive"],
            implicatures=[], confidence=0.75, timestamp=789.0,
        )
        payload = pickle.dumps(value)
        self.assertIn(b"core.language_analysis", payload)
        self.assertIs(type(pickle.loads(payload)), extracted.LanguageAnalysis)
        self.assertEqual(pickle.loads(payload), value)

    def test_semantic_parser_characterization(self):
        extracted = self._extracted()
        parser = extracted.SemanticParser()
        cases = {
            "Alice wants coffee in Paris": {
                "predicate": "alice",
                "arguments": {"agent": [], "patient": ["wants", "coffee", "in", "paris"], "theme": []},
                "modifiers": ["in"],
                "frame": "general_action",
            },
            "I think they are right, but actually not": {
                "predicate": "think",
                "arguments": {"agent": ["i"], "patient": ["they", "are", "right,", "but", "actually", "not"], "theme": []},
                "modifiers": [],
                "frame": "cognition",
            },
            "hear music quickly with headphones": {
                "predicate": "hear",
                "arguments": {"agent": [], "patient": ["music", "quickly", "with", "headphones"], "theme": []},
                "modifiers": ["quickly", "with"],
                "frame": "perception",
            },
            "is is not": {
                "predicate": "is",
                "arguments": {"agent": [], "patient": ["is", "not"], "theme": []},
                "modifiers": [],
                "frame": "general_action",
            },
            "": {
                "predicate": "unknown",
                "arguments": {"agent": [], "patient": [], "theme": []},
                "modifiers": [],
                "frame": "general_action",
            },
            None: {
                "predicate": "none",
                "arguments": {"agent": [], "patient": [], "theme": []},
                "modifiers": [],
                "frame": "general_action",
            },
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parser.parse(text), expected)

    def test_pragmatics_characterization_and_ignored_context(self):
        extracted = self._extracted()
        theory_of_mind = object()
        analyzer = extracted.PragmaticsAnalyzer(theory_of_mind=theory_of_mind)
        self.assertIs(analyzer.tom, theory_of_mind)
        expected = {
            "I think they are right, but actually not": {
                "speech_act": "assertive",
                "implicatures": ["hedging_uncertainty", "contrast_expectation"],
                "politeness_level": 0.0,
                "is_ironic": False,
                "formality": "neutral",
            },
            "please, would you go?": {
                "speech_act": "directive",
                "implicatures": ["possible_underspecification"],
                "politeness_level": 1.0,
                "is_ironic": False,
                "formality": "neutral",
            },
            "Absolutely terrible, thanks!": {
                "speech_act": "expressive",
                "implicatures": ["possible_underspecification"],
                "politeness_level": 0.5,
                "is_ironic": True,
                "formality": "neutral",
            },
            "furthermore, yeah, consequently": {
                "speech_act": "assertive",
                "implicatures": ["possible_underspecification"],
                "politeness_level": 0.0,
                "is_ironic": False,
                "formality": "formal",
            },
            "This?": {
                "speech_act": "assertive",
                "implicatures": ["possible_underspecification"],
                "politeness_level": 0.0,
                "is_ironic": False,
                "formality": "neutral",
            },
            "Thanksgiving!": {
                "speech_act": "expressive",
                "implicatures": ["possible_underspecification"],
                "politeness_level": 0.5,
                "is_ironic": False,
                "formality": "neutral",
            },
            "farewell": {
                "speech_act": "assertive",
                "implicatures": ["hedging_uncertainty", "possible_underspecification"],
                "politeness_level": 0.0,
                "is_ironic": False,
                "formality": "neutral",
            },
        }
        for text, expected_features in expected.items():
            with self.subTest(text=text):
                baseline = analyzer.analyze_pragmatics(text)
                self.assertEqual(baseline, expected_features)
                self.assertEqual(
                    analyzer.analyze_pragmatics(text, {"speaker": "contradictory"}),
                    baseline,
                )

    def test_real_language_system_keeps_extracted_components_and_discourse_facade(self):
        extracted = self._extracted()
        with redirect_stdout(StringIO()):
            system = legacy.RealLanguageUnderstandingSystem(theory_of_mind="tom")
        self.assertIs(type(system.semantic_parser), extracted.SemanticParser)
        self.assertIs(type(system.pragmatics_analyzer), extracted.PragmaticsAnalyzer)
        self.assertIs(type(system.discourse_processor), legacy.DiscourseProcessor)
        with patch.object(legacy.time, "time", return_value=1234.5):
            result = system.understand("Alice wants coffee, please", {"speaker": "A"})
        self.assertIs(type(result), legacy.LanguageAnalysis)
        self.assertEqual(result.text, "Alice wants coffee, please")
        self.assertEqual(
            result.semantic_structure,
            {
                "predicate": "alice",
                "arguments": {"agent": [], "patient": ["wants", "coffee,", "please"], "theme": []},
                "modifiers": [],
                "frame": "general_action",
            },
        )
        self.assertEqual(
            result.pragmatic_features,
            {
                "speech_act": "directive",
                "implicatures": ["possible_underspecification"],
                "politeness_level": 0.5,
                "is_ironic": False,
                "formality": "neutral",
            },
        )
        self.assertEqual(result.intent, "command")
        self.assertEqual(result.speech_acts, ["directive"])
        self.assertEqual(result.implicatures, ["possible_underspecification"])
        self.assertEqual(result.discourse_relations, [])
        self.assertAlmostEqual(result.confidence, 0.85)
        self.assertEqual(result.timestamp, 1234.5)
        self.assertIs(system.analyses[-1], result)
        self.assertEqual(system.total_analyses, 1)
        self.assertEqual(system.intent_counts, {"command": 1})


if __name__ == "__main__":
    unittest.main()
