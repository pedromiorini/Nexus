"""Contrato do classificador genérico da mutação cognitiva.

Critérios C1–C7 e N1–N5 em
docs/agentes/CLASSIFICADOR_MUTACAO_GENERICO_PRE_REGISTRO_2026-12-10.md,
gravados antes deste arquivo e antes da correção. Não nomeia mutante dentro
do classificador: os nomes abaixo são do contrato, não da função que rotula.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from test_cognitivo_mutation_parallel_contract import Project, synthetic_catalog  # noqa: E402
from tools import cognitivo_mutation as cm  # noqa: E402
from tools.targeted_mutation import COPY_IGNORE  # noqa: E402

BASE = "10479ee1f751d9d12a0d28e592541a4f3c2f82d3"
IDENTITY_SHA256 = "0b2245d434fb8d09e6a93493efb25b9ba8a295da02e7f2526bae932e61d2e94e"
REPLACEMENT_SHA256_EXCEPT_KWARGS = "2b154d367ad32ee94287db8f8aa4e4f82e273c18172005e3f41d9f2e23a56267"
PINNED_N9 = {
    "test_cognitivo_mutation_parallel_contract.py":
        "856106ddfd54430fc4d71ab05c9e6b6e0abfc58c6102c6d66e7bc7a073bd50c5",
    "test_ci_gate_shard_contract.py":
        "9ffa6a6cddebc57a55da41cdb8fb6bcd27b434f103baddbf9c8bf62955b1a2e1",
}
KWARGS_MUTANT = "cf_explicit_kwargs_ignored"
FALSE_KILLS = (
    (
        "cm_stats_dimensions_dropped",
        "test_contextual_memory_contract.ContextualMemoryExtractionContractTests"
        ".test_pre_registered_checks_match_the_frozen_fingerprint",
    ),
    (
        "sn_stats_avg_floor_two",
        "test_semantic_networks_contract.SemanticNetworksExtractionContractTests"
        ".test_pre_registered_checks_match_the_frozen_fingerprint",
    ),
    (
        "sn_stats_avg_only_active",
        "test_semantic_networks_contract.SemanticNetworksExtractionContractTests"
        ".test_pre_registered_checks_match_the_frozen_fingerprint",
    ),
    (
        "tr_stats_relations_zero",
        "test_temporal_reasoning_contract.TemporalReasoningExtractionContractTests"
        ".test_pre_registered_checks_match_the_frozen_fingerprint",
    ),
)
_RAN_LINE = re.compile(r"^Ran ([0-9]+) tests? in [0-9.]+s$", re.M)
_FAILED_LINE = re.compile(r"^FAILED \(([^)\n]*)\)$", re.M)
_OK_LINE = re.compile(r"^OK(?: \([^)\n]*\))?$", re.M)
_BAR_ALPHABET = list("abcFAIL:=() \n-_x.")


def _block(kind: str, title: str, body: str) -> str:
    return f"{'=' * 70}\n{kind}: {title}\n{'-' * 70}\n{body.rstrip(chr(10))}\n"


def _report(blocks: list[str], *, ran: str, footer: str, banner: str = "") -> str:
    text = "".join(blocks)
    text += f"{'-' * 70}\n{ran}\n\n{footer}\n"
    return text + banner


def _behavior_report(banner: str = "") -> str:
    return _report(
        [_block("FAIL", "test_f (test_mod.T.test_f)", "AssertionError: 1 != 2")],
        ran="Ran 1 test in 0.001s",
        footer="FAILED (failures=1)",
        banner=banner,
    )


def _extractor_block() -> str:
    body = (
        'Traceback (most recent call last):\n'
        '  File "test_contextual_memory_contract.py", line 70, in _checks\n'
        "    eval_contextual_memory()\n"
        '  File "tools/cognitivo_eval.py", line 5101, in contextual_memory_source_text\n'
        "    end = src.index(end_marker)\n"
        "ValueError: substring not found\n"
    )
    return _block("ERROR", "test_fingerprint (test_mod.T.test_fingerprint)", body)


def _load_block() -> str:
    body = (
        "Traceback (most recent call last):\n"
        '  File "unittest/loader.py", line 162, in loadTestsFromName\n'
        "ImportError: Failed to import test module: test_mod\n"
        "SyntaxError: invalid syntax\n"
    )
    return _block("ERROR", "test_mod (unittest.loader._FailedTest.test_mod)", body)


def _identity_blob(mutations) -> str:
    return "\n".join(
        f"{m.name}\0{m.target}\0{m.needle}\0{','.join(m.tests)}" for m in mutations
    )


def _replacement_blob(mutations) -> str:
    return "\n".join(
        f"{m.name}\0{'' if m.name == KWARGS_MUTANT else m.replacement}" for m in mutations
    )


def _pins(text: str) -> dict:
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "EXISTING_TEST_SHA256":
                    return ast.literal_eval(node.value)
    raise AssertionError("EXISTING_TEST_SHA256 ausente")


def _banner_keeps_single_summary(banner: str) -> bool:
    for line in banner.splitlines():
        if _RAN_LINE.match(line) or _FAILED_LINE.match(line) or _OK_LINE.match(line):
            return False
    return True


class ClassifierRules(unittest.TestCase):
    def classify(self, code, output):
        fn = getattr(cm, "classify_result", None)
        self.assertTrue(callable(fn), "classify_result ausente")
        return fn(code, output)

    def test_c2_behavior_is_killed_with_banner_after_summary(self):
        banner = (
            "⚠️  psutil not available - install for system monitoring\n"
            "⚠️  FAISS/SentenceTransformers not available - using keyword fallback\n"
            f"{'=' * 70}\nFAIL: not-a-unittest-event\nthis banner is after the summary\n"
        )
        output = _behavior_report(banner)
        self.assertEqual(self.classify(1, output), "killed")
        self.assertIn("Ran 1 test in 0.001s", output)
        self.assertGreater(output.index(banner), output.index("FAILED (failures=1)"))

    def test_c3_extractor_only_is_harness_failure_and_mixed_is_killed(self):
        only = _report(
            [_extractor_block()],
            ran="Ran 1 test in 0.002s",
            footer="FAILED (errors=1)",
        )
        self.assertEqual(self.classify(1, only), "harness_failure")
        mixed = _report(
            [
                _block("FAIL", "test_f (test_mod.T.test_f)", "AssertionError: nope"),
                _extractor_block(),
            ],
            ran="Ran 2 tests in 0.003s",
            footer="FAILED (failures=1, errors=1)",
        )
        self.assertEqual(self.classify(1, mixed), "killed")
        other_file = _report(
            [_block(
                "ERROR",
                "test_f (test_mod.T.test_f)",
                '  File "core/cognitivo/contextual_memory.py", line 4, in stats\n'
                "ValueError: substring not found\n",
            )],
            ran="Ran 1 test in 0.001s",
            footer="FAILED (errors=1)",
        )
        self.assertEqual(self.classify(1, other_file), "killed")

    def test_c4_timeout_missing_duplicate_divergent_and_load_are_inconclusive(self):
        killed = _behavior_report()
        self.assertEqual(self.classify(124, killed), "inconclusive")
        self.assertEqual(self.classify(1, "SyntaxError: invalid syntax\n"), "inconclusive")
        duplicated = killed + "\n" + killed
        self.assertEqual(self.classify(1, duplicated), "inconclusive")
        divergent = _report(
            [_block("FAIL", "test_f (test_mod.T.test_f)", "AssertionError: 1 != 2")],
            ran="Ran 2 tests in 0.001s",
            footer="FAILED (failures=2)",
        )
        self.assertEqual(self.classify(1, divergent), "inconclusive")
        load_only = _report(
            [_load_block()],
            ran="Ran 1 test in 0.001s",
            footer="FAILED (errors=1)",
        )
        self.assertEqual(self.classify(1, load_only), "inconclusive")
        mixed_load = _report(
            [_load_block(), _extractor_block()],
            ran="Ran 2 tests in 0.001s",
            footer="FAILED (errors=2)",
        )
        self.assertEqual(self.classify(1, mixed_load), "inconclusive")
        expected_only = _report(
            [],
            ran="Ran 1 test in 0.001s",
            footer="FAILED (expected failures=1)",
        )
        self.assertEqual(self.classify(1, expected_only), "inconclusive")

    def test_c5_ok_is_survived_and_rc_zero_without_ok_is_not(self):
        ok = f"{'-' * 70}\nRan 3 tests in 0.010s\n\nOK\n"
        self.assertEqual(self.classify(0, ok), "survived")
        skipped = f"{'-' * 70}\nRan 3 tests in 0.010s\n\nOK (skipped=2)\n"
        self.assertEqual(self.classify(0, skipped), "survived")
        self.assertEqual(self.classify(0, f"{'-' * 70}\nRan 1 test in 0.001s\n"), "inconclusive")
        self.assertEqual(self.classify(0, _behavior_report()), "inconclusive")
        self.assertEqual(self.classify(2, _behavior_report()), "inconclusive")

    def test_invalid_types_are_inconclusive(self):
        killed = _behavior_report()
        self.assertEqual(self.classify(True, killed), "inconclusive")
        self.assertEqual(self.classify(False, "OK"), "inconclusive")
        self.assertEqual(self.classify(1.0, killed), "inconclusive")
        self.assertEqual(self.classify(float("nan"), killed), "inconclusive")
        self.assertEqual(self.classify(float("inf"), killed), "inconclusive")
        self.assertEqual(self.classify(-1, killed), "inconclusive")
        self.assertEqual(self.classify(1, None), "inconclusive")
        self.assertEqual(self.classify(1, b"FAILED"), "inconclusive")
        self.assertEqual(self.classify("1", killed), "inconclusive")

    @given(st.text(alphabet=_BAR_ALPHABET, max_size=160))
    @settings(max_examples=40, deadline=None)
    def test_banner_without_a_second_summary_stays_killed(self, banner):
        if not _banner_keeps_single_summary(banner):
            return
        self.assertEqual(self.classify(1, _behavior_report(banner)), "killed")


class CatalogAndPins(unittest.TestCase):
    def classify(self, code, output):
        fn = getattr(cm, "classify_result", None)
        self.assertTrue(callable(fn), "classify_result ausente")
        return fn(code, output)

    def _run(self, mutation, tests, workdir: Path) -> tuple[int, str]:
        target = workdir / mutation.target
        original = target.read_text(encoding="utf-8")
        self.assertEqual(original.count(mutation.needle), 1, mutation.name)
        target.write_text(original.replace(mutation.needle, mutation.replacement, 1), encoding="utf-8")
        try:
            env = {**os.environ, "PYTHONPATH": str(workdir), "PYTHONDONTWRITEBYTECODE": "1"}
            completed = subprocess.run(
                [sys.executable, "-m", "unittest", *tests],
                cwd=workdir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=180,
            )
        finally:
            target.write_text(original, encoding="utf-8")
        return completed.returncode, completed.stdout

    def test_c1_four_false_kills_die_by_assertion_not_extractor_crash(self):
        by_name = {m.name: m for m in cm.MUTATIONS}
        with tempfile.TemporaryDirectory(prefix="cm-c1-") as tmp:
            workdir = Path(tmp) / "repo"
            shutil.copytree(ROOT, workdir, ignore=COPY_IGNORE)
            for name, test in FALSE_KILLS:
                with self.subTest(name=name):
                    code, output = self._run(by_name[name], (test,), workdir)
                    self.assertNotIn("ValueError: substring not found", output)
                    self.assertIn("AssertionError", output)
                    self.assertEqual(self.classify(code, output), "killed")

    def test_c6_explicit_kwargs_compiles_and_dies_by_behavior(self):
        mutation = next(m for m in cm.MUTATIONS if m.name == KWARGS_MUTANT)
        self.assertNotIn("#", mutation.replacement)
        source = (ROOT / mutation.target).read_text(encoding="utf-8")
        mutated = source.replace(mutation.needle, mutation.replacement, 1)
        try:
            compile(mutated, mutation.target, "exec")
        except SyntaxError as exc:
            self.fail(f"SyntaxError: {exc}")
        with tempfile.TemporaryDirectory(prefix="cm-c6-") as tmp:
            workdir = Path(tmp) / "repo"
            shutil.copytree(ROOT, workdir, ignore=COPY_IGNORE)
            code, output = self._run(mutation, mutation.tests, workdir)
        self.assertNotIn("SyntaxError: invalid syntax", output)
        self.assertEqual(self.classify(code, output), "killed")

    def test_c7_every_catalog_mutant_compiles(self):
        for mutation in cm.MUTATIONS:
            source = (ROOT / mutation.target).read_text(encoding="utf-8")
            mutated = source.replace(mutation.needle, mutation.replacement, 1)
            with self.subTest(name=mutation.name):
                compile(mutated, str(ROOT / mutation.target), "exec")

    def test_n1_catalog_identity_and_other_replacements_stay(self):
        self.assertEqual(len(cm.MUTATIONS), 1146)
        self.assertEqual(len({m.name for m in cm.MUTATIONS}), 1146)
        self.assertEqual(
            hashlib.sha256(_identity_blob(cm.MUTATIONS).encode()).hexdigest(),
            IDENTITY_SHA256,
        )
        self.assertEqual(
            hashlib.sha256(_replacement_blob(cm.MUTATIONS).encode()).hexdigest(),
            REPLACEMENT_SHA256_EXCEPT_KWARGS,
        )

    def test_n2_only_the_two_authorized_n9_pins_change(self):
        old = subprocess.check_output(
            ["git", "show", f"{BASE}:test_episodic_b2b_open_current_contract.py"],
            cwd=ROOT,
        )
        old_pins = _pins(old.decode())
        new_pins = _pins((ROOT / "test_episodic_b2b_open_current_contract.py").read_text(encoding="utf-8"))
        self.assertEqual(set(old_pins), set(new_pins))
        changed = {key for key in old_pins if old_pins[key] != new_pins[key]}
        self.assertEqual(changed, set(PINNED_N9))
        for name, old_hash in PINNED_N9.items():
            self.assertEqual(old_pins[name], old_hash)
            current = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            self.assertEqual(new_pins[name], current)
            self.assertNotEqual(current, old_hash)

    def test_n5_classifier_has_no_mutant_name_hash_or_python_path(self):
        blobs = []
        for name in ("classify_result", "_failure_events", "_event_kind", "run_tests_full"):
            fn = getattr(cm, name, None)
            self.assertTrue(callable(fn), name)
            blobs.append(inspect.getsource(fn))
        source = "\n".join(blobs)
        for mutation in cm.MUTATIONS:
            self.assertNotIn(mutation.name, source)
        self.assertIsNone(re.search(r"\b[0-9a-f]{64}\b", source))
        for forbidden in ("python3.11", "python3.13", "/usr/bin/python", "cpython"):
            self.assertNotIn(forbidden, source)
        self.assertNotIn("sys.executable =", source)


class SummaryAndExtractor(unittest.TestCase):
    def test_summary_grows_harness_and_inconclusive_and_all_killed_exits_0(self):
        catalog = [m for m in synthetic_catalog() if m.name == "kills-f"]
        with Project() as project:
            report = project.root / "report.json"
            code = cm.main(["--jobs", "1"], mutations=catalog, root=project.root, report=report)
            data = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual(
            data["summary"],
            {
                "declared": 1,
                "killed": 1,
                "survived": 0,
                "not_applied": 0,
                "harness_failure": 0,
                "inconclusive": 0,
            },
        )

    def test_timeout_through_the_cognitive_runner_is_inconclusive(self):
        if not hasattr(cm, "subprocess"):
            self.fail("saída integral ausente: timeout ainda conta como killed")
        with Project() as project, mock.patch(
            "tools.cognitivo_mutation.subprocess.run",
            side_effect=subprocess.TimeoutExpired("x", 1),
        ):
            result = cm.evaluate_mutation(project.root, synthetic_catalog()[0])
        self.assertEqual((result["status"], result["exit_code"]), ("inconclusive", 124))

    def test_public_source_text_still_raises_without_the_end_marker(self):
        from tools import cognitivo_eval

        cases = (
            (cognitivo_eval.contextual_memory_source_text, cognitivo_eval._CM_MARKER),
            (cognitivo_eval.semantic_networks_source_text, cognitivo_eval._SN_MARKER),
            (cognitivo_eval.temporal_reasoning_source_text, cognitivo_eval._TR_MARKER),
        )
        for fn, marker in cases:
            with self.subTest(fn=fn.__name__):
                with self.assertRaises(ValueError):
                    fn("nothing here")
                with self.assertRaises(ValueError):
                    fn("x\n" + marker + "\nno end")

    def test_sha_path_matches_the_public_slice_and_falls_back_to_eof(self):
        from tools import cognitivo_eval

        fn = getattr(cognitivo_eval, "_fingerprint_source_text", None)
        self.assertTrue(callable(fn), "fallback EOF ausente no caminho de SHA")
        samples = (
            (
                cognitivo_eval.contextual_memory_source_text,
                cognitivo_eval._contextual_memory_source_sha,
                "core/cognitivo/contextual_memory.py",
                cognitivo_eval._CM_MARKER,
                cognitivo_eval._CM_END,
            ),
            (
                cognitivo_eval.semantic_networks_source_text,
                cognitivo_eval._semantic_networks_source_sha,
                "core/cognitivo/semantic_networks.py",
                cognitivo_eval._SN_MARKER,
                cognitivo_eval._SN_END,
            ),
            (
                cognitivo_eval.temporal_reasoning_source_text,
                cognitivo_eval._temporal_reasoning_source_sha,
                "core/cognitivo/temporal_reasoning.py",
                cognitivo_eval._TR_MARKER,
                cognitivo_eval._TR_END,
            ),
        )
        for public, sha, path, marker, end in samples:
            with self.subTest(path=path):
                text = (ROOT / path).read_text(encoding="utf-8")
                self.assertEqual(fn(text, marker, end), public(text))
                self.assertEqual(
                    sha(),
                    hashlib.sha256(public(text).encode()).hexdigest(),
                )
                present = "prefix\n" + marker + "\nmiddle\n" + end + "\nafter\n"
                self.assertEqual(fn(present, marker, end), public(present))
                missing = "prefix\n" + marker + "\nmiddle without end\n"
                with self.assertRaises(ValueError):
                    public(missing)
                got = fn(missing, marker, end)
                self.assertIn(marker, got)
                self.assertIn("middle without end", got)
                self.assertNotIn(end, got)
                with self.assertRaises(ValueError):
                    fn("no marker at all", marker, end)


if __name__ == "__main__":
    unittest.main()
