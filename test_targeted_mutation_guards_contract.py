"""Contrato dos 6 mutantes de guarda de tipo (#244 x2, #247, #249, #250, #251).

Arquivo NOVO (proposto). Estatico: nao roda os testes mutados (isso e o gate
`python tools/targeted_mutation.py`, que deve sair com 100/100 mortos).
"""
import hashlib
import unittest
from pathlib import Path

from tools import targeted_mutation as tm

ROOT = Path(__file__).resolve().parent
LEGACY_COUNT = 94
# Includes the tool_cache_executor_uses_snapshot retarget and earlier retargets.
LEGACY_IDENTITY_SHA256 = "3f902972809493a5bf2e4dc6232704ca96d406ba20633debcf60153d814f473f"
GUARDS = {
    "queue_export_snapshot_flag_exact_bool": ("core/deferred_task_queue.py", "test_deferred_snapshot_flag_contract.py"),
    "queue_restore_snapshot_flag_exact_bool": ("core/deferred_task_queue.py", "test_deferred_snapshot_flag_contract.py"),
    "temporal_export_snapshot_flag_exact_bool": ("core/temporal_facts.py", "test_temporal_snapshot_flag_contract.py"),
    "vita_recovery_export_flag_exact_bool": ("vita/nexus_constitutional_bridge_v3.py", "test_recovery_diagnostics_flag_contract.py"),
    "episodic_search_include_current_open_exact_bool": ("core/cognitivo/episodic_memory.py", "test_episodic_open_flag_contract.py"),
    "episodic_search_status_must_be_str": ("core/cognitivo/episodic_memory.py", "test_episodic_status_type_contract.py"),
}


def _blob(mutations):
    return "\n".join("\0".join([m.name, m.target, m.needle, m.replacement, ",".join(m.tests)]) for m in mutations)


class GuardMutantContract(unittest.TestCase):
    def by_name(self):
        return {m.name: m for m in tm.MUTATIONS}

    def test_c1_the_six_guard_mutants_are_declared_once(self):
        names = [m.name for m in tm.MUTATIONS]
        self.assertEqual(len(names), len(set(names)))
        for name in GUARDS:
            self.assertEqual(names.count(name), 1, name)

    def test_c2_each_mutant_targets_its_file_and_its_own_contract_test(self):
        found = self.by_name()
        for name, (target, test) in GUARDS.items():
            m = found[name]
            self.assertEqual(m.target, target, name)
            self.assertEqual(m.tests, (test,), name)
            self.assertTrue((ROOT / test).is_file(), test)

    def test_c3_needle_matches_exactly_once_and_the_mutated_file_compiles(self):
        found = self.by_name()
        for name, (target, _test) in GUARDS.items():
            m = found[name]
            source = (ROOT / target).read_text(encoding="utf-8")
            self.assertEqual(source.count(m.needle), 1, name)
            self.assertNotEqual(m.needle, m.replacement, name)
            mutated = source.replace(m.needle, m.replacement, 1)
            compile(mutated, target, "exec")  # SyntaxError reprova

    def test_c4_each_mutant_removes_exactly_the_guard(self):
        found = self.by_name()
        for name in GUARDS:
            m = found[name]
            self.assertIn("raise TypeError", m.needle, name)
            self.assertNotIn("raise TypeError", m.replacement, name)

    def test_n1_legacy_catalog_is_unchanged(self):
        legacy = tm.MUTATIONS[:LEGACY_COUNT]
        self.assertEqual(len(legacy), LEGACY_COUNT)
        self.assertTrue(all(m.name not in GUARDS for m in legacy))
        self.assertEqual(hashlib.sha256(_blob(legacy).encode()).hexdigest(), LEGACY_IDENTITY_SHA256)
        self.assertEqual(len(tm.MUTATIONS), LEGACY_COUNT + len(GUARDS) + 2)  # + 2 mutantes il_consolidate_*_flag_exact_bool


if __name__ == "__main__":
    unittest.main()
