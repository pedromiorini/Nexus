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

    def test_moved_definitions_match_the_preregistered_source_fingerprint(self):
        module_path = ROOT / "core" / "immutable_log.py"
        self.assertTrue(module_path.is_file(), "core.immutable_log module is absent")
        source = module_path.read_text(encoding="utf-8")
        lines = source.splitlines(keepends=True)
        tree = ast.parse(source)
        definitions = {
            node.name: node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name in {"LogEntry", "RealImmutableLog"}
        }
        self.assertEqual(set(definitions), {"LogEntry", "RealImmutableLog"})
        source_segments = []
        for name in ("LogEntry", "RealImmutableLog"):
            node = definitions[name]
            start_line = min(
                [node.lineno, *(decorator.lineno for decorator in node.decorator_list)]
            )
            source_segments.extend(lines[start_line - 1 : node.end_lineno])
        fingerprint = hashlib.sha256(
            "".join(source_segments).encode("utf-8")
        ).hexdigest()
        self.assertEqual(
            fingerprint,
            "c77950b7ee8c4ba39aaf790dc7a3ba177870bd1647e2ec6eb7d2909aa716df5c",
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
