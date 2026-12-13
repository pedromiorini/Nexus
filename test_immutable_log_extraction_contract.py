"""Contrato de extração move-only de RealImmutableLog."""
import ast
import hashlib
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class ImmutableLogExtractionContractTests(unittest.TestCase):
    def test_module_import_does_not_load_constitutional_brain(self):
        code = (
            "import sys; import core.immutable_log; "
            "assert 'core.constitutional_brain' not in sys.modules"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            f"isolated import failed (rc={result.returncode}):\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )

    def test_monolith_reexports_the_exact_extracted_types(self):
        module_path = ROOT / "core" / "immutable_log.py"
        self.assertTrue(module_path.is_file(), "core.immutable_log module is absent")

        import core.constitutional_brain as brain
        from core import immutable_log

        self.assertIs(brain.LogEntry, immutable_log.LogEntry)
        self.assertIs(brain.RealImmutableLog, immutable_log.RealImmutableLog)
        self.assertEqual(brain.LogEntry.__module__, "core.immutable_log")
        self.assertEqual(brain.RealImmutableLog.__module__, "core.immutable_log")

    def test_moved_definitions_match_the_preregistered_ast_fingerprint(self):
        module_path = ROOT / "core" / "immutable_log.py"
        self.assertTrue(module_path.is_file(), "core.immutable_log module is absent")
        tree = ast.parse(module_path.read_text(encoding="utf-8"))
        definitions = {
            node.name: node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name in {"LogEntry", "RealImmutableLog"}
        }
        self.assertEqual(set(definitions), {"LogEntry", "RealImmutableLog"})
        fingerprint = hashlib.sha256(
            "\n".join(
                ast.dump(definitions[name], include_attributes=False)
                for name in ("LogEntry", "RealImmutableLog")
            ).encode("utf-8")
        ).hexdigest()
        self.assertEqual(
            fingerprint,
            "d6845420b632f028b73d9bfe915f8ea2ba780ec597176350485504e681c68fdb",
        )

        facade = ast.parse((ROOT / "core" / "constitutional_brain.py").read_text(encoding="utf-8"))
        self.assertFalse(
            any(
                isinstance(node, ast.ClassDef) and node.name in {"LogEntry", "RealImmutableLog"}
                for node in facade.body
            ),
            "the facade must reexport, not redefine, the moved classes",
        )

    def test_log_types_remain_outside_the_cognitive_package_exports(self):
        from core import cognitivo

        self.assertFalse(hasattr(cognitivo, "LogEntry"))
        self.assertFalse(hasattr(cognitivo, "RealImmutableLog"))
        self.assertNotIn("LogEntry", cognitivo.__all__)
        self.assertNotIn("RealImmutableLog", cognitivo.__all__)


if __name__ == "__main__":
    unittest.main()
