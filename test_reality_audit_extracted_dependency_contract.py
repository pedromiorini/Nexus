import tempfile
import unittest
from pathlib import Path

from tools.reality_audit import collect_static_evidence, markdown


class RealityAuditExtractedDependencyContractTests(unittest.TestCase):
    def test_optional_dependency_marker_in_extracted_module_is_counted(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            core = root / "core"
            core.mkdir()
            (core / "constitutional_brain.py").write_text(
                "class Monolith:\n    pass\n", encoding="utf-8"
            )
            (core / "future_memory.py").write_text(
                "# NEXUS_EXTRACTED_CORE_MODULE\n"
                'OPTIONAL_BACKEND_WARNING = "FAISS/SentenceTransformers not available"\n',
                encoding="utf-8",
            )

            evidence = collect_static_evidence(root)

        self.assertEqual(
            evidence["optional_dependency_warnings"],
            ["FAISS/SentenceTransformers"],
        )
        self.assertEqual(evidence["core_lines"], 2)
        rendered = markdown(
            {
                "static_evidence": evidence,
                "claims": [],
                "code_claims": [],
                "code_claim_inventory": {
                    "by_level": {
                        "strong_capability_claim": 0,
                        "scientific_terminology": 0,
                        "neutral_identifier": 0,
                    },
                    "items": [],
                },
                "referenced_paths": [],
                "risks": [],
                "next_actions": [],
            }
        )
        self.assertIn(
            "| Dependências opcionais sinalizadas | 1 (FAISS/SentenceTransformers) |",
            rendered,
        )


if __name__ == "__main__":
    unittest.main()
