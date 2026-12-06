"""Contracts for source fingerprints when mutation removes an end sentinel."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import cognitivo_eval


_CASES = (
    (
        "contextual_memory",
        "_contextual_memory_source_sha",
        "contextual_memory_source_text",
        "_CM_MARKER",
        "_CM_END",
        "core/cognitivo/contextual_memory.py",
    ),
    (
        "semantic_networks",
        "_semantic_networks_source_sha",
        "semantic_networks_source_text",
        "_SN_MARKER",
        "_SN_END",
        "core/cognitivo/semantic_networks.py",
    ),
    (
        "temporal_reasoning",
        "_temporal_reasoning_source_sha",
        "temporal_reasoning_source_text",
        "_TR_MARKER",
        "_TR_END",
        "core/cognitivo/temporal_reasoning.py",
    ),
)


class CognitiveSourceHashFallbackContractTests(unittest.TestCase):
    def _hash_from_source(self, hash_name, relative_path, source):
        with tempfile.TemporaryDirectory(prefix="nexus-source-hash-") as temp_dir:
            root = Path(temp_dir)
            target = root / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source, encoding="utf-8")
            with mock.patch.object(cognitivo_eval, "ROOT", root):
                return getattr(cognitivo_eval, hash_name)()

    @staticmethod
    def _expected_component_text(source, marker, end_marker=None):
        marker_index = source.index(marker)
        line_start = source.rfind("\n", 0, marker_index - 1) + 1
        end = len(source)
        if end_marker is not None:
            end = source.index(end_marker, marker_index) + len(end_marker)
        return source[line_start:end]

    def test_fingerprint_uses_file_tail_if_mutation_removes_end_sentinel(self):
        for module, hash_name, _, marker_name, _, relative_path in _CASES:
            with self.subTest(module=module):
                marker = getattr(cognitivo_eval, marker_name)
                source = (
                    f"# outside preamble\n\n{marker}\n"
                    "    changed_stat = 1\n# remaining module source\n"
                )
                changed_source = source.replace("changed_stat = 1", "changed_stat = 2")
                expected_text = self._expected_component_text(source, marker)

                actual = self._hash_from_source(hash_name, relative_path, source)
                self.assertEqual(
                    actual, hashlib.sha256(expected_text.encode()).hexdigest()
                )
                self.assertNotEqual(
                    actual,
                    self._hash_from_source(hash_name, relative_path, changed_source),
                )

    def test_fingerprint_stays_bounded_when_end_sentinel_exists(self):
        for module, hash_name, _, marker_name, end_name, relative_path in _CASES:
            with self.subTest(module=module):
                marker = getattr(cognitivo_eval, marker_name)
                end_marker = getattr(cognitivo_eval, end_name)
                source = (
                    f"# outside preamble\n\n{marker}\n"
                    f"    component_stat = 1\n{end_marker}\n# outside component\n"
                )
                expected_text = self._expected_component_text(
                    source, marker, end_marker
                )
                expected = hashlib.sha256(expected_text.encode()).hexdigest()

                self.assertEqual(
                    self._hash_from_source(hash_name, relative_path, source),
                    expected,
                )

    def test_fingerprint_still_requires_start_sentinel(self):
        for module, hash_name, _, _, _, relative_path in _CASES:
            with self.subTest(module=module):
                with self.assertRaises(ValueError):
                    self._hash_from_source(
                        hash_name,
                        relative_path,
                        "ordinary module text without the component marker\n",
                    )

    def test_source_text_helpers_remain_strict_without_end_sentinel(self):
        for module, _, text_name, marker_name, _, _ in _CASES:
            with self.subTest(module=module):
                marker = getattr(cognitivo_eval, marker_name)
                with self.assertRaises(ValueError):
                    getattr(cognitivo_eval, text_name)(
                        f"# outside preamble\n\n{marker}\nmutated source without end\n"
                    )


if __name__ == "__main__":
    unittest.main()
