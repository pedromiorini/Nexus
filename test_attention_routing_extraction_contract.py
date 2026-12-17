"""Contrato move-only do POST49 e de sua fachada legada."""
import ast
import base64
import copy
import hashlib
import importlib
import inspect
import math
import os
import pickle
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
import unittest

import core.constitutional_brain as legacy
from tools.reality_audit import extracted_module_files

ROOT = Path(__file__).resolve().parent
PUBLIC_NAMES = (
    "AttentionRequest",
    "AttentionRoute",
    "AttentionAllocation",
    "RealAttentionRoutingSystem",
)
BASE_CLASS_AST_SHA256 = {
    "AttentionRequest": "3a7accd684ae221b2305b7fbc6aa6d1ccdd5c0f72881fa68e02022e6f13a5e47",
    "AttentionRoute": "3d953b4953dedce820e9eabc4731de13e98ebdd7efa83d11609838d44b73f8f2",
    "AttentionAllocation": "7ebe3a25696d4aa57250c490efc82f7c02763e07f1d703e4bee6b0005688bca5",
    "RealAttentionRoutingSystem": "2fd9d7412d23811b30a76f8ce1c8f9169d7be7b9b3216c597565a83ee4ff17ba",
}
LEGACY_PICKLE = (
    "gASVjAIAAAAAAAAojBljb3JlLmNvbnN0aXR1dGlvbmFsX2JyYWlulIwQQXR0ZW50aW9uUmVxdWVzdJSTlCmBlH2UKIwKcmVxdWVzdF9pZJSMDmxlZ2FjeS1yZXF1ZXN0lIwNc291cmNlX21vZHVsZZSMBm1lbW9yeZSMCHByaW9yaXR5lEc/5mZmZmZmZowHdXJnZW5jeZRHP9MzMzMzMzOMB2NvbnRlbnSUjA1yZW1lbWJlciBwYXN0lHViaACMDkF0dGVudGlvblJvdXRllJOUKYGUfZQojAhyb3V0ZV9pZJSMDGxlZ2FjeS1yb3V0ZZSMB3JlcXVlc3SUaAOMDnRhcmdldF9tb2R1bGVzlF2UKGgIjAlleGVjdXRpdmWUZYwNcm91dGluZ19zY29yZZRHP+MzMzMzMzN1YmgAjBNBdHRlbnRpb25BbGxvY2F0aW9ulJOUKYGUfZQojA1hbGxvY2F0aW9uX2lklIwRbGVnYWN5LWFsbG9jYXRpb26UjAZtb2R1bGWUaAiMEGF0dGVudGlvbl9hbW91bnSURz/gAAAAAAAAjAhkdXJhdGlvbpRHP/AAAAAAAAB1YmgAjBpSZWFsQXR0ZW50aW9uUm91dGluZ1N5c3RlbZSTlCmBlH2UKIwJYXR0ZW50aW9ulE5oFk6MBnJvdXRlcpROjA1yZXF1ZXN0X3F1ZXVllF2UaANhjA1hY3RpdmVfcm91dGVzlF2UaA9hjAthbGxvY2F0aW9uc5RdlGgaYYwOdG90YWxfcmVxdWVzdHOUSwGMDHRvdGFsX3JvdXRlc5RLAYwRdG90YWxfYWxsb2NhdGlvbnOUSwGMEWF2Z19yb3V0aW5nX3Njb3JllEc/4zMzMzMzM3VidJQu"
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
module = importlib.import_module("core.attention_routing")
assert tuple(module.__all__) == (
    "AttentionRequest", "AttentionRoute", "AttentionAllocation",
    "RealAttentionRoutingSystem",
)
assert "core.constitutional_brain" not in sys.modules
assert "numpy" not in sys.modules
assert not any(name == "vita" or name.startswith("vita.") for name in sys.modules)
print("IMPORT_SIDE_EFFECTS=none")
"""


def _extracted():
    spec = importlib.util.find_spec("core.attention_routing")
    if spec is None:
        raise AssertionError("core.attention_routing must be importable")
    return importlib.import_module("core.attention_routing")


def _new_system(api):
    with redirect_stdout(StringIO()):
        return api.RealAttentionRoutingSystem()


def _behavior_snapshot(api):
    system = _new_system(api)
    system.submit_attention_request("source", "low", 0.2, 0.2)
    system.submit_attention_request("source", "tie-first", 0.6, 0.4)
    system.submit_attention_request("source", "tie-second", 0.4, 0.6)
    system.submit_attention_request("source", "high", 0.9, 0.9)
    queue_order = tuple(request.content for request in system.request_queue)

    request = api.AttentionRequest(
        "route-request", "source", 0.8, 0.4,
        "remember think plan feel decide create",
    )
    route = system.route_attention(request)
    allocations = system.allocate_attention(route, total_attention=1.2)
    empty_route = api.AttentionRoute("empty-route", request, [], 0.5)
    empty_allocations = system.allocate_attention(empty_route)
    routing_stats = system.get_statistics()

    processing = _new_system(api)
    first_low = processing.submit_attention_request("source", "remember low-first", 0.0, 0.0)
    highest = processing.submit_attention_request("source", "remember highest", 1.0, 1.0)
    second_low = processing.submit_attention_request("source", "remember low-second", 0.0, 0.0)
    processed_contents = tuple(
        processing.process_next_request().request.content for _ in range(3)
    )
    process_stats = processing.get_statistics()
    empty_next = processing.process_next_request()
    unchanged_stats = processing.get_statistics()

    return {
        "queue_order": queue_order,
        "route_targets": tuple(route.target_modules),
        "route_score": route.routing_score,
        "allocation_values": tuple(
            (item.module, item.attention_amount, item.duration) for item in allocations
        ),
        "empty_targets": tuple(system._determine_target_modules("unmatched")),
        "empty_allocations": tuple(empty_allocations),
        "routing_stats": routing_stats,
        "process_order": processed_contents,
        "expected_process_order": (highest.content, first_low.content, second_low.content),
        "process_stats": process_stats,
        "empty_next": empty_next,
        "empty_queue_stats_unchanged": unchanged_stats == process_stats,
    }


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


class AttentionRoutingExtractionContractTests(unittest.TestCase):
    def test_legacy_behavior_characterization_on_the_unextracted_facade(self):
        trace = _behavior_snapshot(legacy)
        self.assertEqual(
            trace["queue_order"],
            ("high", "tie-first", "tie-second", "low"),
        )
        self.assertEqual(trace["route_targets"], (
            "memory", "reasoning", "planning", "emotion", "executive"
        ))
        self.assertAlmostEqual(trace["route_score"], 11 / 15)
        self.assertEqual(trace["allocation_values"], tuple(
            (name, 0.24, 1.0)
            for name in ("memory", "reasoning", "planning", "emotion", "executive")
        ))
        self.assertEqual(trace["empty_targets"], ("executive",))
        self.assertEqual(trace["empty_allocations"], ())
        self.assertEqual(
            {key: value for key, value in trace["routing_stats"].items() if key != "avg_routing_score"},
            {
                "total_requests": 4,
                "total_routes": 1,
                "total_allocations": 5,
                "queue_size": 4,
                "active_routes": 1,
            },
        )
        self.assertAlmostEqual(trace["routing_stats"]["avg_routing_score"], 11 / 15)
        self.assertEqual(trace["process_order"], trace["expected_process_order"])
        self.assertEqual(
            {key: value for key, value in trace["process_stats"].items() if key != "avg_routing_score"},
            {
                "total_requests": 3,
                "total_routes": 3,
                "total_allocations": 6,
                "queue_size": 0,
                "active_routes": 3,
            },
        )
        self.assertAlmostEqual(trace["process_stats"]["avg_routing_score"], 0.3)
        self.assertIsNone(trace["empty_next"])
        self.assertTrue(trace["empty_queue_stats_unchanged"])

    def test_existing_dataclasses_do_not_add_validation_or_coercion(self):
        request = legacy.AttentionRequest(
            "unchecked", "source", True, float("nan"), "content"
        )
        self.assertIs(request.priority, True)
        self.assertTrue(math.isnan(request.urgency))

    def test_extracted_behavior_matches_the_frozen_legacy_trace(self):
        self.assertEqual(_behavior_snapshot(_extracted()), _behavior_snapshot(legacy))

    def test_extracted_classes_match_the_unextracted_base_ast(self):
        source = (ROOT / "core" / "attention_routing.py").read_text(encoding="utf-8")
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

    def test_extracted_module_exports_same_facade_objects_and_owns_reflection(self):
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
            node
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == "core.attention_routing"
        ]
        self.assertEqual(len(imports), 1)
        self.assertEqual(tuple(alias.name for alias in imports[0].names), PUBLIC_NAMES)
        extracted = _extracted()
        for name in PUBLIC_NAMES:
            self.assertIs(getattr(legacy, name), getattr(extracted, name))

    def test_standalone_import_has_no_facade_or_optional_dependency_side_effects(self):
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
        self.assertEqual(result.stdout.strip(), "IMPORT_SIDE_EFFECTS=none")
        self.assertEqual(result.stderr, "")

    def test_reality_audit_discovers_the_standalone_module(self):
        discovered = {
            path.relative_to(ROOT).as_posix()
            for path in extracted_module_files(ROOT)
        }
        self.assertIn("core/attention_routing.py", discovered)

    def test_legacy_pickle_fixture_and_new_pickle_round_trip(self):
        old_request, old_route, old_allocation, old_system = pickle.loads(
            base64.b64decode(LEGACY_PICKLE)
        )
        extracted = _extracted()
        for value, name in (
            (old_request, "AttentionRequest"),
            (old_route, "AttentionRoute"),
            (old_allocation, "AttentionAllocation"),
            (old_system, "RealAttentionRoutingSystem"),
        ):
            with self.subTest(legacy_type=name):
                self.assertIs(type(value), getattr(extracted, name))
        self.assertIs(old_route.request, old_request)
        self.assertIs(old_system.request_queue[0], old_request)

        request = extracted.AttentionRequest("new", "memory", 0.7, 0.3, "remember")
        route = extracted.AttentionRoute("new-route", request, ["memory"], 0.5)
        allocation = extracted.AttentionAllocation("new-allocation", "memory", 1.0, 1.0)
        system = _new_system(extracted)
        system.request_queue = [request]
        payload = pickle.dumps((request, route, allocation, system), protocol=4)
        self.assertIn(b"core.attention_routing", payload)
        restored = pickle.loads(payload)
        self.assertIs(type(restored[0]), extracted.AttentionRequest)
        self.assertIs(type(restored[1]), extracted.AttentionRoute)
        self.assertIs(type(restored[2]), extracted.AttentionAllocation)
        self.assertIs(type(restored[3]), extracted.RealAttentionRoutingSystem)
        self.assertIs(restored[1].request, restored[0])
        self.assertIs(restored[3].request_queue[0], restored[0])

    def test_complete_brain_wires_enabled_and_disabled_modes(self):
        signature = inspect.signature(legacy.CompleteNexusBrain.__init__)

        def make_brain(enabled):
            kwargs = {
                name: False
                for name in signature.parameters
                if name.startswith("enable_")
            }
            kwargs.update(
                db_prefix=":memory:",
                enable_router=True,
                enable_integration_orchestration=True,
                enable_attention=True,
                enable_executive_functions=True,
                enable_attention_routing=enabled,
            )
            with redirect_stdout(StringIO()):
                brain = legacy.CompleteNexusBrain(**kwargs)
            self.addCleanup(brain.episodic_memory.close)
            return brain

        enabled = make_brain(True)
        self.assertIs(type(enabled.attention_routing), _extracted().RealAttentionRoutingSystem)
        self.assertIs(enabled.attention_routing.attention, enabled.attention)
        self.assertIs(enabled.attention_routing.executive, enabled.executive)
        self.assertIs(enabled.attention_routing.router, enabled.router)

        disabled = make_brain(False)
        self.assertFalse(disabled.enable_attention_routing)
        self.assertIsNone(disabled.attention_routing)


if __name__ == "__main__":
    unittest.main()
