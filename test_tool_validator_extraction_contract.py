import inspect
import pickle
import subprocess
import sys
import unittest
from pathlib import Path
from typing import get_type_hints

import core.tool_validator as extracted

_DIRECT_IMPORT_TYPE_HINTS = tuple(
    get_type_hints(getattr(extracted.ToolValidator, method_name))
    for method_name in (
        "validate_timeout_seconds",
        "validate_tool_definition",
        "validate_parameters",
    )
)

from core.constitutional_brain import ToolDefinition as PublicToolDefinition  # noqa: E402
from core.constitutional_brain import ToolValidator as PublicToolValidator  # noqa: E402

ROOT = Path(__file__).resolve().parent


class ToolValidatorExtractionContractTests(unittest.TestCase):
    def test_legacy_module_reexports_same_objects_with_extracted_metadata(self):
        self.assertIs(PublicToolValidator, extracted.ToolValidator)
        self.assertIs(PublicToolDefinition, getattr(extracted, "ToolDefinition", None))
        for obj in (PublicToolDefinition, PublicToolValidator):
            with self.subTest(obj=obj.__name__):
                self.assertEqual(obj.__module__, extracted.__name__)
                self.assertIs(inspect.getmodule(obj), extracted)

    def test_type_hints_resolve_to_the_public_definition_type_when_imported_first(self):
        for hints in _DIRECT_IMPORT_TYPE_HINTS:
            with self.subTest(hints=hints):
                self.assertIs(hints["tool"], PublicToolDefinition)

    def test_public_methods_resolve_to_the_extracted_module(self):
        for method_name in (
            "validate_timeout_seconds",
            "validate_tool_definition",
            "validate_parameters",
        ):
            with self.subTest(method=method_name):
                method = getattr(extracted.ToolValidator, method_name)
                self.assertEqual(method.__module__, extracted.__name__)
                self.assertIs(inspect.getmodule(method), extracted)

    def test_direct_import_resolves_hints_without_loading_the_monolith(self):
        script = (
            "import inspect, sys, typing; "
            "import core.tool_validator as extracted; "
            "hints = typing.get_type_hints(extracted.ToolValidator.validate_tool_definition); "
            "assert hints['tool'].__name__ == 'ToolDefinition'; "
            "assert inspect.getmodule(extracted.ToolValidator) is extracted; "
            "assert 'core.constitutional_brain' not in sys.modules"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_legacy_pickle_lookup_path_remains_readable(self):
        for obj in (PublicToolDefinition, PublicToolValidator):
            with self.subTest(obj=obj.__name__):
                original_module = obj.__module__
                obj.__module__ = "core.constitutional_brain"
                try:
                    old_path_pickle = pickle.dumps(obj, protocol=4)
                finally:
                    obj.__module__ = original_module
                self.assertIs(pickle.loads(old_path_pickle), obj)


if __name__ == "__main__":
    unittest.main()
