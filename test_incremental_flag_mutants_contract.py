"""Contrato dos 2 mutantes da guarda de bool exato de consolidate_learning (#254).

Arquivo NOVO (proposto). Estatico: nao roda os testes mutados (isso e o gate
`python tools/targeted_mutation.py`, que deve sair com 102/102 mortos).
Nao fixa o tamanho total do catalogo: so o prefixo legado de 100 (identidade) e
a presenca, uma vez cada, dos 2 nomes novos no fim.
"""
import hashlib
import unittest
from pathlib import Path

from tools import targeted_mutation as tm

ROOT = Path(__file__).resolve().parent
LEGACY_COUNT = 100
# Includes the tool_cache_executor_uses_snapshot retarget and earlier retargets.
LEGACY_IDENTITY_SHA256 = "0f7a77be80b333f82e3e283f6ba323d20dfdd8128b2cc1f282407dd9613d6f89"
TARGET = "core/cognitivo/incremental_learner.py"
CONTRACT = "test_incremental_flag_bool_contract.py"
GUARDS = {
    "il_consolidate_pattern_flag_exact_bool": 'raise TypeError("run_pattern_detection must be bool")',
    "il_consolidate_decay_flag_exact_bool": 'raise TypeError("run_decay must be bool")',
}


def _blob(mutations):
    return "\n".join("\0".join([m.name, m.target, m.needle, m.replacement, ",".join(m.tests)]) for m in mutations)


class IncrementalFlagMutantContract(unittest.TestCase):
    def by_name(self):
        return {m.name: m for m in tm.MUTATIONS}

    def test_c1_the_two_guard_mutants_are_declared_once_at_the_end(self):
        names = [m.name for m in tm.MUTATIONS]
        self.assertEqual(len(names), len(set(names)))
        for name in GUARDS:
            self.assertEqual(names.count(name), 1, name)
        self.assertEqual(names[LEGACY_COUNT:LEGACY_COUNT + len(GUARDS)], list(GUARDS))

    def test_c2_each_mutant_targets_the_learner_and_its_own_contract_test(self):
        found = self.by_name()
        self.assertTrue((ROOT / CONTRACT).is_file(), CONTRACT)
        for name in GUARDS:
            self.assertEqual(found[name].target, TARGET, name)
            self.assertEqual(found[name].tests, (CONTRACT,), name)

    def test_c3_needle_matches_exactly_once_and_the_mutated_file_compiles(self):
        found = self.by_name()
        source = (ROOT / TARGET).read_text(encoding="utf-8")
        for name in GUARDS:
            m = found[name]
            self.assertEqual(source.count(m.needle), 1, name)
            self.assertNotEqual(m.needle, m.replacement, name)
            compile(source.replace(m.needle, m.replacement, 1), TARGET, "exec")  # SyntaxError reprova

    def test_c4_each_mutant_removes_exactly_its_guard(self):
        found = self.by_name()
        source = (ROOT / TARGET).read_text(encoding="utf-8")
        for name, raise_line in GUARDS.items():
            m = found[name]
            self.assertIn(raise_line, m.needle, name)
            self.assertEqual(m.needle.count("raise TypeError"), 1, name)
            self.assertNotIn("raise TypeError", m.replacement, name)
            mutated = source.replace(m.needle, m.replacement, 1)
            self.assertEqual(source.count("raise TypeError") - mutated.count("raise TypeError"), 1, name)
            self.assertNotIn(raise_line, mutated, name)

    def test_n1_legacy_catalog_is_unchanged(self):
        legacy = tm.MUTATIONS[:LEGACY_COUNT]
        self.assertEqual(len(legacy), LEGACY_COUNT)
        self.assertTrue(all(m.name not in GUARDS for m in legacy))
        self.assertEqual(hashlib.sha256(_blob(legacy).encode()).hexdigest(), LEGACY_IDENTITY_SHA256)
        self.assertGreaterEqual(len(tm.MUTATIONS), LEGACY_COUNT + len(GUARDS))


if __name__ == "__main__":
    unittest.main()
