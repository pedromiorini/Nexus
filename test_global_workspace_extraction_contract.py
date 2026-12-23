import pickle
import subprocess
import sys
import unittest
from pathlib import Path

import core.global_workspace as extracted
from core.constitutional_brain import ConsciousContent as PublicConsciousContent
from core.constitutional_brain import GlobalWorkspace as PublicGlobalWorkspace

ROOT = Path(__file__).resolve().parent


class GlobalWorkspaceExtractionContractTests(unittest.TestCase):
    def test_legacy_facade_reexports_the_extracted_objects(self):
        self.assertIs(PublicConsciousContent, extracted.ConsciousContent)
        self.assertIs(PublicGlobalWorkspace, extracted.GlobalWorkspace)
        for obj in (extracted.ConsciousContent, extracted.GlobalWorkspace):
            with self.subTest(obj=obj.__name__):
                self.assertEqual(obj.__module__, extracted.__name__)

    def test_direct_import_does_not_load_the_monolith(self):
        script = (
            "import inspect, sys; "
            "import core.global_workspace as extracted; "
            "assert inspect.getmodule(extracted.ConsciousContent) is extracted; "
            "assert inspect.getmodule(extracted.GlobalWorkspace) is extracted; "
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

    def test_new_and_legacy_pickle_module_paths_resolve(self):
        content = extracted.ConsciousContent(
            content_id="sample",
            content_type="thought",
            content="sample",
            salience=0.7,
            source_module="test",
            timestamp=1.0,
        )
        workspace = extracted.GlobalWorkspace()
        workspace.submit_content(content)
        values = (
            extracted.ConsciousContent,
            extracted.GlobalWorkspace,
            content,
            workspace,
        )

        for value in values:
            owner = value if isinstance(value, type) else type(value)
            for module_name in (extracted.__name__, "core.constitutional_brain"):
                with self.subTest(value=type(value).__name__, module=module_name):
                    original_module = owner.__module__
                    owner.__module__ = module_name
                    try:
                        payload = pickle.dumps(value, protocol=4)
                    finally:
                        owner.__module__ = original_module
                    restored = pickle.loads(payload)
                    if isinstance(value, type):
                        self.assertIs(restored, value)
                    else:
                        self.assertIs(type(restored), type(value))
                        self.assertEqual(restored.__dict__, value.__dict__)


if __name__ == "__main__":
    unittest.main()
