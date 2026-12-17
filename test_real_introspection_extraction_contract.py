"""Contrato move-only do mecanismo de introspecção e da fachada legada."""
import ast
import base64
import copy
import hashlib
import importlib
import inspect
import os
import pickle
from contextlib import redirect_stdout
from dataclasses import fields
from io import StringIO
from pathlib import Path
import subprocess
import sys
import unittest

import core.constitutional_brain as legacy
from tools.reality_audit import extracted_module_files

ROOT = Path(__file__).resolve().parent
PUBLIC_NAMES = (
    "CognitiveState",
    "IntrospectiveInsight",
    "ProcessTrace",
    "RealIntrospectionEngine",
)
BASE_CLASS_AST_SHA256 = {
    "CognitiveState": "fb3a6439b111abb5d7437443535817e787fb502d8cd5836b5e95f71bdaaff680",
    "IntrospectiveInsight": "b00f2ebd363c817780169fdf0dc48c6d8bfbb9981f2f5b13b3c2f8e75a1acadc",
    "ProcessTrace": "dfcb7921d6d598786e2594c613dcefb88c227063fe4f0fffac2f20c020971b1a",
    "RealIntrospectionEngine": "4ed3b84f666a60b26fe5710a2d51fcd00c5b8e07097aa6c1781d74c0a493a12f",
}
LEGACY_PICKLE = (
    "gASVVwMAAAAAAAAojBljb3JlLmNvbnN0aXR1dGlvbmFsX2JyYWlulIwOQ29nbml0aXZlU3RhdGWUk5QpgZR9lCiMCHN0YXRlX2lklIwMbGVnYWN5LXN0YXRllIwJdGltZXN0YW1wlEdAXtAAAAAAAIwOYWN0aXZlX21vZHVsZXOUXZQojAZtZW1vcnmUjAlyZWFzb25pbmeUZYwPcHJvY2Vzc2luZ19sb2FklEc/1mZmZmZmZowQY29uZmlkZW5jZV9sZXZlbJRHP+oAAAAAAACMDWN1cnJlbnRfZm9jdXOUjAxsZWdhY3kgZm9jdXOUdWJoAIwUSW50cm9zcGVjdGl2ZUluc2lnaHSUk5QpgZR9lCiMCmluc2lnaHRfaWSUjA5sZWdhY3ktaW5zaWdodJSMDGluc2lnaHRfdHlwZZSMCmxpbWl0YXRpb26UjAtkZXNjcmlwdGlvbpSMEmxlZ2FjeSBkZXNjcmlwdGlvbpSMCHNldmVyaXR5lEc/4zMzMzMzM4wPcmVjb21tZW5kYXRpb25zlF2UKIwCcjGUjAJyMpRldWJoAIwMUHJvY2Vzc1RyYWNllJOUKYGUfZQojAh0cmFjZV9pZJSMDGxlZ2FjeS10cmFjZZSMDHByb2Nlc3NfbmFtZZSMDmxlZ2FjeS1wcm9jZXNzlIwFc3RlcHOUXZQojAZzdGVwLWGUjAZzdGVwLWKUZYwIZHVyYXRpb26URz/0AAAAAAAAjAdzdWNjZXNzlImMC2JvdHRsZW5lY2tzlF2UjBNMb25nIGV4ZWN1dGlvbiB0aW1llGF1YmgAjBdSZWFsSW50cm9zcGVjdGlvbkVuZ2luZZSTlCmBlH2UKIwNbWV0YWNvZ25pdGlvbpROjA1jb25zY2lvdXNuZXNzlE6MA3JzaZROjBBjb2duaXRpdmVfc3RhdGVzlF2UjA1jdXJyZW50X3N0YXRllE6MDnByb2Nlc3NfdHJhY2VzlF2UjAhpbnNpZ2h0c5RdlIwVdG90YWxfc3RhdGVzX2V4YW1pbmVklEsAjBh0b3RhbF9pbnNpZ2h0c19nZW5lcmF0ZWSUSwCMFXRvdGFsX2JpYXNlc19kZXRlY3RlZJRLAIwOYXZnX2NvbmZpZGVuY2WURwAAAAAAAAAAdWJ0lC4="
)
ISOLATED_IMPORT = r"""
import importlib
import sys
class BlockFacadeAndOptionalModules:
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".")[0]
        if fullname == "core.constitutional_brain" or root in {"numpy", "vita"}:
            raise ImportError("blocked module: " + fullname)
        return None
sys.meta_path.insert(0, BlockFacadeAndOptionalModules())
module = importlib.import_module("core.introspection_engine")
assert tuple(module.__all__) == (
    "CognitiveState", "IntrospectiveInsight", "ProcessTrace", "RealIntrospectionEngine",
)
assert "core.constitutional_brain" not in sys.modules
assert "numpy" not in sys.modules
assert not any(name == "vita" or name.startswith("vita.") for name in sys.modules)
print("IMPORT_SIDE_EFFECTS=none")
"""


def _extracted():
    spec = importlib.util.find_spec("core.introspection_engine")
    if spec is None:
        raise AssertionError("core.introspection_engine must be importable")
    return importlib.import_module("core.introspection_engine")


def _new_engine(api=legacy, **kwargs):
    with redirect_stdout(StringIO()):
        return api.RealIntrospectionEngine(**kwargs)


def _state(api, index, load, confidence, focus="same", modules=None):
    return api.CognitiveState(
        f"state-{index}",
        float(index),
        [f"module-{index}"] if modules is None else modules,
        load,
        confidence,
        focus,
    )


def _trace(api, index, success, process_name=None):
    return api.ProcessTrace(
        f"trace-{index}",
        process_name or f"process-{index}",
        [f"step-{index}"],
        0.25,
        success,
        [],
    )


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


class RealIntrospectionBehaviorContractTests(unittest.TestCase):
    def test_dataclass_field_order_and_confidence_formula_and_recursive_mean(self):
        expected_fields = {
            "CognitiveState": (
                "state_id", "timestamp", "active_modules", "processing_load",
                "confidence_level", "current_focus",
            ),
            "IntrospectiveInsight": (
                "insight_id", "insight_type", "description", "severity", "recommendations",
            ),
            "ProcessTrace": (
                "trace_id", "process_name", "steps", "duration", "success", "bottlenecks",
            ),
        }
        for name, expected in expected_fields.items():
            with self.subTest(dataclass=name):
                self.assertEqual(tuple(field.name for field in fields(getattr(legacy, name))), expected)

        engine = _new_engine()
        active_modules = ["memory", "reasoning", "planning", "emotion"]
        states = []
        confidences = (0.65, 0.7, 1.0)
        samples = (
            (active_modules, 0.2, "first"),
            (["a"] * 8, 0.8, "second"),
            (["a"] * 10, 0.0, "third"),
        )
        running_mean = 0.0
        for index, ((modules, load, focus), expected) in enumerate(zip(samples, confidences)):
            state = engine.examine_cognitive_state(modules, load, focus)
            states.append(state)
            with self.subTest(state=index):
                self.assertAlmostEqual(state.confidence_level, expected)
                running_mean = expected if index == 0 else (running_mean + expected) / 2
                self.assertAlmostEqual(engine.avg_confidence, running_mean)
                self.assertIsInstance(state.timestamp, float)
                self.assertIsInstance(state.state_id, str)
        self.assertIs(states[0].active_modules, active_modules)
        self.assertIs(engine.current_state, states[-1])
        self.assertEqual(engine.total_states_examined, 3)
        self.assertAlmostEqual(engine._calculate_confidence(0.0, 10), 1.0)
        self.assertAlmostEqual(engine._calculate_confidence(0.0, 20), 1.0)
        self.assertAlmostEqual(engine._calculate_confidence(1.0, 0), 0.25)

    def test_confidence_accepts_existing_unvalidated_values_without_coercion(self):
        engine = _new_engine()
        active_modules = ("one", "two")
        state = engine.examine_cognitive_state(active_modules, True, "unchecked")
        self.assertIs(state.active_modules, active_modules)
        self.assertIs(state.processing_load, True)
        self.assertAlmostEqual(state.confidence_level, (0.5 + 0.2) / 2)
        malformed = legacy.CognitiveState(1, "timestamp", None, "load", 0, 42)
        self.assertEqual(malformed.state_id, 1)
        self.assertEqual(malformed.timestamp, "timestamp")
        self.assertIsNone(malformed.active_modules)
        self.assertEqual(malformed.current_focus, 42)

    def test_trace_bottleneck_thresholds_and_insight_side_effects(self):
        engine = _new_engine()
        exact_boundary_steps = [f"step-{i}" for i in range(10)]
        boundary = engine.trace_cognitive_process(
            "boundary", exact_boundary_steps, 1.0, False
        )
        self.assertEqual(boundary.bottlenecks, [])
        self.assertIs(boundary.steps, exact_boundary_steps)
        self.assertFalse(boundary.success)
        self.assertEqual(engine.insights, [])
        self.assertEqual(engine.total_insights_generated, 0)

        slow = engine.trace_cognitive_process("slow", ["one"], 1.000001, True)
        self.assertEqual(slow.bottlenecks, ["Long execution time"])
        self.assertEqual(engine.insights[-1].insight_type, "limitation")
        self.assertEqual(
            engine.insights[-1].description,
            "Process 'slow' has bottlenecks: Long execution time",
        )
        self.assertEqual(engine.insights[-1].severity, 0.6)
        self.assertEqual(
            engine.insights[-1].recommendations,
            ["Optimize critical path", "Reduce number of steps", "Parallelize when possible"],
        )

        too_many = engine.trace_cognitive_process(
            "many", [f"step-{i}" for i in range(11)], 1.0, True
        )
        self.assertEqual(too_many.bottlenecks, ["Too many steps"])
        both = engine.trace_cognitive_process(
            "both", [f"step-{i}" for i in range(11)], 1.01, True
        )
        self.assertEqual(both.bottlenecks, ["Long execution time", "Too many steps"])
        negative_duration = engine.trace_cognitive_process("negative", ["one"], -0.1, True)
        self.assertEqual(negative_duration.bottlenecks, [])
        self.assertEqual(engine.total_insights_generated, 3)
        self.assertEqual(len(engine.process_traces), 5)

    def test_trace_preserves_tuple_steps_and_non_boolean_success_value(self):
        engine = _new_engine()
        steps = ("a", "b")
        trace = engine.trace_cognitive_process("unchecked", steps, 0.0, 1)
        self.assertIs(trace.steps, steps)
        self.assertIs(trace.success, 1)
        self.assertEqual(trace.bottlenecks, [])

    def test_patterns_use_strict_thresholds_and_need_three_recent_states(self):
        engine = _new_engine()
        engine.cognitive_states = [
            _state(legacy, i, 0.8, 0.5, focus=f"focus-{i}") for i in range(5)
        ]
        self.assertEqual(engine.detect_cognitive_patterns(), ["Scattered focus pattern"])

        engine.cognitive_states = [
            _state(legacy, i, 0.81, 0.49, focus="repeated") for i in range(3)
        ]
        self.assertEqual(
            engine.detect_cognitive_patterns(),
            ["High processing load pattern", "Low confidence pattern"],
        )
        engine.cognitive_states = [
            _state(legacy, i, 0.99, 0.01, focus=f"focus-{i}") for i in range(2)
        ]
        self.assertEqual(engine.detect_cognitive_patterns(), [])

    def test_patterns_consider_only_the_last_ten_states(self):
        engine = _new_engine()
        engine.cognitive_states = [_state(legacy, 0, 1.0, 0.0, "old")]
        engine.cognitive_states.extend(
            _state(legacy, i, 0.79, 0.6, "same") for i in range(1, 11)
        )
        self.assertEqual(engine.detect_cognitive_patterns(), [])

    def test_module_bias_uses_last_five_states_and_counts_each_detection(self):
        engine = _new_engine()
        engine.cognitive_states = [_state(legacy, 0, 0.1, 0.9, modules=["old-a", "old-b", "old-c"])]
        engine.cognitive_states.extend(
            _state(legacy, i, 0.1, 0.9, modules=["recent-only"])
            for i in range(1, 6)
        )
        first = engine.detect_biases()
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0].insight_type, "bias")
        self.assertEqual(
            first[0].description,
            "Module usage bias: Using only few modules consistently",
        )
        self.assertEqual(first[0].severity, 0.5)
        self.assertEqual(
            first[0].recommendations,
            ["Diversify module usage", "Explore alternative approaches"],
        )
        self.assertEqual(engine.total_biases_detected, 1)
        self.assertEqual(engine.total_insights_generated, 1)
        self.assertIs(engine.insights[-1], first[0])
        second = engine.detect_biases()
        self.assertEqual(len(second), 1)
        self.assertEqual(engine.total_biases_detected, 2)
        self.assertEqual(engine.total_insights_generated, 2)

    def test_exactly_three_modules_does_not_trigger_module_bias(self):
        engine = _new_engine()
        modules = (["a"], ["b"], ["c"], ["a"], ["b"])
        engine.cognitive_states = [
            _state(legacy, i, 0.1, 0.9, modules=list(value))
            for i, value in enumerate(modules)
        ]
        self.assertEqual(engine.detect_biases(), [])
        self.assertEqual(engine.total_biases_detected, 0)
        self.assertEqual(engine.total_insights_generated, 0)

    def test_failure_rate_uses_last_five_and_strictly_exceeds_point_six(self):
        engine = _new_engine()
        engine.process_traces = [_trace(legacy, 0, False)] + [
            _trace(legacy, i, success) for i, success in enumerate(
                (False, False, False, True, True), start=1
            )
        ]
        # The six-record rate is above 0.6; the most recent five are exactly 0.6.
        self.assertEqual(engine.detect_biases(), [])
        self.assertEqual(engine.total_biases_detected, 0)

        engine.process_traces[-1].success = False
        detected = engine.detect_biases()
        self.assertEqual(len(detected), 1)
        self.assertEqual(detected[0].insight_type, "limitation")
        self.assertEqual(detected[0].description, "High failure rate in recent processes")
        self.assertEqual(detected[0].severity, 0.7)
        self.assertEqual(
            detected[0].recommendations,
            ["Review process logic", "Increase validation", "Adjust parameters"],
        )
        self.assertEqual(engine.total_biases_detected, 0)
        self.assertEqual(engine.total_insights_generated, 1)

    def test_reflection_recommendations_and_statistics_keep_existing_shape(self):
        engine = _new_engine()
        engine.avg_confidence = 0.59
        engine.total_states_examined = 7
        engine.total_biases_detected = 4
        engine.total_insights_generated = 3
        engine.cognitive_states = [
            _state(legacy, i, 0.81, 0.6, focus="same") for i in range(3)
        ]
        engine.process_traces = [_trace(legacy, i, True) for i in range(2)]
        analysis = engine.reflect_on_performance()
        self.assertEqual(
            analysis,
            {
                "overall_confidence": 0.59,
                "total_states_examined": 7,
                "patterns_detected": ["High processing load pattern"],
                "biases_detected": 4,
                "insights_generated": 3,
                "recommendations": [
                    "Increase confidence through validation",
                    "Address detected biases",
                    "Optimize resource usage",
                ],
            },
        )
        self.assertEqual(
            engine.get_statistics(),
            {
                "total_states_examined": 7,
                "total_insights_generated": 3,
                "total_biases_detected": 4,
                "avg_confidence": 0.59,
                "active_patterns": 1,
                "process_traces": 2,
            },
        )

        at_boundary = _new_engine()
        at_boundary.avg_confidence = 0.6
        at_boundary.total_biases_detected = 3
        at_boundary.cognitive_states = [
            _state(legacy, i, 0.8, 0.5, focus="same") for i in range(5)
        ]
        self.assertEqual(at_boundary.reflect_on_performance()["recommendations"], [])


class RealIntrospectionExtractionCompatibilityTests(unittest.TestCase):
    def test_extracted_classes_match_frozen_pre_move_ast(self):
        source = (ROOT / "core" / "introspection_engine.py").read_text(encoding="utf-8")
        definitions = {
            node.name: node
            for node in ast.parse(source).body
            if isinstance(node, ast.ClassDef) and node.name in PUBLIC_NAMES
        }
        self.assertEqual(set(definitions), set(PUBLIC_NAMES))
        for name in PUBLIC_NAMES:
            with self.subTest(name=name):
                digest = hashlib.sha256(
                    repr(_canonical_ast(_normalized_docstring_whitespace(definitions[name]))).encode()
                ).hexdigest()
                self.assertEqual(digest, BASE_CLASS_AST_SHA256[name])

    def test_extracted_classes_are_the_facade_objects_and_own_reflection(self):
        extracted = _extracted()
        self.assertEqual(tuple(extracted.__all__), PUBLIC_NAMES)
        for name in PUBLIC_NAMES:
            with self.subTest(name=name):
                value = getattr(extracted, name)
                self.assertIs(value, getattr(legacy, name))
                self.assertEqual(value.__module__, extracted.__name__)
                self.assertIs(inspect.getmodule(value), extracted)

    def test_facade_reexports_instead_of_redefining_the_classes(self):
        source = (ROOT / "core" / "constitutional_brain.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        defined_names = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
        self.assertTrue(defined_names.isdisjoint(PUBLIC_NAMES))
        imports = [
            node for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == "core.introspection_engine"
        ]
        self.assertEqual(len(imports), 1)
        self.assertEqual(tuple(alias.name for alias in imports[0].names), PUBLIC_NAMES)
        extracted = _extracted()
        for name in PUBLIC_NAMES:
            self.assertIs(getattr(legacy, name), getattr(extracted, name))

    def test_standalone_import_does_not_load_facade_or_optional_dependencies(self):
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
        self.assertEqual(result.stdout.strip(), "IMPORT_SIDE_EFFECTS=none")
        self.assertEqual(result.stderr, "")

    def test_reality_audit_discovers_the_standalone_module(self):
        discovered = {
            path.relative_to(ROOT).as_posix()
            for path in extracted_module_files(ROOT)
        }
        self.assertIn("core/introspection_engine.py", discovered)

    def test_legacy_pickle_fixture_and_new_pickle_round_trip(self):
        old_state, old_insight, old_trace, old_engine = pickle.loads(
            base64.b64decode(LEGACY_PICKLE)
        )
        extracted = _extracted()
        for value, name in (
            (old_state, "CognitiveState"),
            (old_insight, "IntrospectiveInsight"),
            (old_trace, "ProcessTrace"),
            (old_engine, "RealIntrospectionEngine"),
        ):
            with self.subTest(legacy_type=name):
                self.assertIs(type(value), getattr(extracted, name))
        self.assertEqual(old_state.active_modules, ["memory", "reasoning"])
        self.assertEqual(old_insight.recommendations, ["r1", "r2"])
        self.assertEqual(old_trace.bottlenecks, ["Long execution time"])

        state = extracted.CognitiveState("new", 1.0, ["memory"], 0.2, 0.7, "focus")
        insight = extracted.IntrospectiveInsight("new-i", "pattern", "desc", 0.4, ["r"])
        trace = extracted.ProcessTrace("new-t", "process", ["step"], 0.5, True, [])
        engine = _new_engine(extracted)
        engine.cognitive_states = [state]
        engine.current_state = state
        engine.insights = [insight]
        engine.process_traces = [trace]
        payload = pickle.dumps((state, insight, trace, engine), protocol=4)
        self.assertIn(b"core.introspection_engine", payload)
        restored = pickle.loads(payload)
        for value, expected, name in zip(
            restored[:3],
            (extracted.CognitiveState, extracted.IntrospectiveInsight, extracted.ProcessTrace),
            PUBLIC_NAMES[:3],
        ):
            with self.subTest(new_type=name):
                self.assertIs(type(value), expected)
        self.assertIs(type(restored[3]), extracted.RealIntrospectionEngine)
        self.assertIs(restored[3].current_state, restored[0])
        self.assertIs(restored[3].insights[0], restored[1])
        self.assertIs(restored[3].process_traces[0], restored[2])

    def test_complete_brain_wires_enabled_and_disabled_modes_and_statistics(self):
        signature = inspect.signature(legacy.CompleteNexusBrain.__init__)

        def make_brain(introspection_enabled):
            kwargs = {
                name: False
                for name in signature.parameters
                if name.startswith("enable_")
            }
            kwargs.update(
                db_prefix=":memory:",
                enable_introspection=introspection_enabled,
                enable_rsi=True,
                enable_metacognition=True,
                enable_consciousness=True,
            )
            with redirect_stdout(StringIO()):
                brain = legacy.CompleteNexusBrain(**kwargs)
            self.addCleanup(brain.episodic_memory.close)
            return brain

        enabled = make_brain(True)
        extracted = _extracted()
        self.assertIs(type(enabled.introspection), extracted.RealIntrospectionEngine)
        self.assertIs(enabled.introspection.metacognition, enabled.metacognition)
        self.assertIs(enabled.introspection.consciousness, enabled.consciousness)
        self.assertIs(enabled.introspection.rsi, enabled.rsi)
        stats = enabled.get_statistics()
        self.assertIn("introspection", stats)
        self.assertEqual(stats["introspection"], enabled.introspection.get_statistics())

        disabled = make_brain(False)
        self.assertFalse(disabled.enable_introspection)
        self.assertIsNone(disabled.introspection)
        self.assertNotIn("introspection", disabled.get_statistics())


if __name__ == "__main__":
    unittest.main()
