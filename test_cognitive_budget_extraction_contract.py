"""Contract for extracting the cognitive budget behind its legacy facade."""
import base64
import importlib
import importlib.util
import inspect
import pickle
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

from core import constitutional_brain as legacy

PUBLIC_NAMES = ("ResourceType", "RealCognitiveBudgetEnforcer")

# Protocol 4 payloads captured from the unextracted implementation at
# ecf74ed67cda87a9f552dd5c480c71de953c6ed3. Their globals use the old facade.
LEGACY_PICKLES = {
    "ResourceType": (
        "gASVRgAAAAAAAACMGWNvcmUuY29uc3RpdHV0aW9uYWxfYnJhaW6UjAxSZXNvdXJjZVR5cGWUk5SMEW1lbW9yeV9yZXRyaWV2YWxzlIWUUpQu"
    ),
    "RealCognitiveBudgetEnforcer": (
        "gASVKQEAAAAAAACMGWNvcmUuY29uc3RpdHV0aW9uYWxfYnJhaW6UjBtSZWFsQ29nbml0aXZlQnVkZ2V0RW5mb3JjZXKUk5QpgZR9lCiMBmxpbWl0c5R9lChoAIwMUmVzb3VyY2VUeXBllJOUjBByZWFzb25pbmdfY3ljbGVzlIWUUpRLZGgIjBFtZW1vcnlfcmV0cmlldmFsc5SFlFKUTfQBaAiMDHRpbWVfc2Vjb25kc5SFlFKUTSwBaAiMDG1lbW9yeV9ieXRlc5SFlFKUSgDh9QVoCIwLbG9nX2VudHJpZXOUhZRSlE3oA3WMBXVzYWdllH2UKGgLSwdoDksAaBFHP/gAAAAAAABoFEsAaBdLAHWMCnNlc3Npb25faWSUjA5TRVNTSU9OLWxlZ2FjeZR1Yi4="
    ),
}


class CognitiveBudgetExtractionContractTests(unittest.TestCase):
    def _extracted(self):
        spec = importlib.util.find_spec("core.cognitive_budget")
        self.assertIsNotNone(spec, "core.cognitive_budget must be importable")
        return importlib.import_module("core.cognitive_budget")

    def test_facade_reexports_identical_objects_with_extracted_reflection(self):
        extracted = self._extracted()
        self.assertEqual(set(extracted.__all__), set(PUBLIC_NAMES))
        for name in PUBLIC_NAMES:
            with self.subTest(name=name):
                value = getattr(extracted, name)
                self.assertIs(value, getattr(legacy, name))
                self.assertEqual(value.__module__, extracted.__name__)
                self.assertIs(inspect.getmodule(value), extracted)
        self.assertIs(
            inspect.getmodule(extracted.ResourceType.REASONING_CYCLES.__class__),
            extracted,
        )

    def test_new_pickles_use_extracted_module_and_round_trip(self):
        extracted = self._extracted()
        budget = extracted.RealCognitiveBudgetEnforcer()
        budget.session_id = "SESSION-new"
        budget.usage[extracted.ResourceType.REASONING_CYCLES] = 7
        budget.usage[extracted.ResourceType.TIME_SECONDS] = 1.5
        values = (
            extracted.ResourceType.MEMORY_RETRIEVALS,
            budget,
        )
        for value in values:
            with self.subTest(value_type=type(value).__name__):
                payload = pickle.dumps(value, protocol=4)
                self.assertIn(extracted.__name__.encode(), payload)
                restored = pickle.loads(payload)
                self.assertIs(type(restored), type(value))
                if isinstance(value, extracted.ResourceType):
                    self.assertIs(restored, value)
                else:
                    self.assertEqual(restored.get_status(), value.get_status())

    def test_pre_extraction_pickles_still_load_and_round_trip(self):
        extracted = self._extracted()
        expected_types = {name: getattr(extracted, name) for name in PUBLIC_NAMES}
        for name, encoded in LEGACY_PICKLES.items():
            with self.subTest(name=name):
                payload = base64.b64decode(encoded)
                self.assertIn(b"core.constitutional_brain", payload)
                value = pickle.loads(payload)
                self.assertIs(type(value), expected_types[name])
                restored_payload = pickle.dumps(value, protocol=4)
                self.assertIn(extracted.__name__.encode(), restored_payload)
                restored = pickle.loads(restored_payload)
                self.assertIs(type(restored), expected_types[name])
                if name == "ResourceType":
                    self.assertIs(restored, value)
                else:
                    self.assertEqual(restored.get_status(), value.get_status())

    def test_extracted_import_precedes_facade_and_legacy_pickles_resolve(self):
        root = Path(__file__).resolve().parent
        script = (
            "import base64, inspect, pickle, sys\n"
            "import core.cognitive_budget as extracted\n"
            "assert 'core.constitutional_brain' not in sys.modules\n"
            "for name in " + repr(PUBLIC_NAMES) + ":\n"
            "    value = getattr(extracted, name)\n"
            "    assert value.__module__ == extracted.__name__\n"
            "    assert inspect.getmodule(value) is extracted\n"
            "for encoded in " + repr(tuple(LEGACY_PICKLES.values())) + ":\n"
            "    value = pickle.loads(base64.b64decode(encoded))\n"
            "    assert type(value).__module__ == extracted.__name__\n"
            "import core.constitutional_brain as legacy\n"
            "assert extracted.ResourceType is legacy.ResourceType\n"
            "assert extracted.RealCognitiveBudgetEnforcer is legacy.RealCognitiveBudgetEnforcer\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=root,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_default_limits_and_status_shape_are_preserved(self):
        extracted = self._extracted()
        budget = extracted.RealCognitiveBudgetEnforcer()
        expected_limits = {
            extracted.ResourceType.REASONING_CYCLES: 100,
            extracted.ResourceType.MEMORY_RETRIEVALS: 500,
            extracted.ResourceType.TIME_SECONDS: 300,
            extracted.ResourceType.MEMORY_BYTES: 100_000_000,
            extracted.ResourceType.LOG_ENTRIES: 1000,
        }
        self.assertEqual(budget.limits, expected_limits)
        self.assertEqual(budget.usage, {resource: 0 for resource in expected_limits})
        self.assertEqual(
            budget.get_status(),
            {
                "session": None,
                "usage": {resource.value: 0 for resource in expected_limits},
                "limits": {resource.value: limit for resource, limit in expected_limits.items()},
            },
        )

    def test_start_session_resets_usage_and_get_status_reports_session(self):
        extracted = self._extracted()
        budget = extracted.RealCognitiveBudgetEnforcer()
        budget.usage[extracted.ResourceType.REASONING_CYCLES] = 4
        with mock.patch.object(extracted.time, "time", return_value=42.0):
            budget.start_session()
        self.assertEqual(budget.session_id, "SESSION-42000")
        self.assertEqual(budget.usage, {resource: 0 for resource in budget.limits})
        self.assertEqual(budget.get_status()["session"], "SESSION-42000")

    def test_request_budget_is_pure_and_reserve_budget_enforces_the_limit(self):
        extracted = self._extracted()
        budget = extracted.RealCognitiveBudgetEnforcer()
        for resource, limit in budget.limits.items():
            with self.subTest(resource=resource.value):
                budget.usage[resource] = limit - 1
                self.assertTrue(budget.request_budget(resource, 1))
                self.assertEqual(budget.usage[resource], limit - 1)
                self.assertTrue(budget.reserve_budget(resource, 1))
                self.assertEqual(budget.usage[resource], limit)
                before = dict(budget.usage)
                self.assertFalse(budget.request_budget(resource, 1))
                self.assertFalse(budget.reserve_budget(resource, 1))
                self.assertEqual(budget.usage, before)

    def test_consume_and_get_status_report_bounded_increment(self):
        extracted = self._extracted()
        budget = extracted.RealCognitiveBudgetEnforcer()
        resource = extracted.ResourceType.MEMORY_RETRIEVALS
        self.assertTrue(budget.consume(resource, 1.5))
        self.assertFalse(budget.consume(resource, budget.limits[resource]))
        status = budget.get_status()
        self.assertEqual(status["usage"][resource.value], 1.5)
        self.assertEqual(status["limits"][resource.value], 500)
        self.assertEqual(budget.usage[resource], 1.5)


if __name__ == "__main__":
    unittest.main()
