"""A12: RealNeuroSymbolicReasoning.reason sinaliza contradição entre memórias.

Critérios pré-registrados (não ajustar depois do GREEN):
- C1: Com "Maria mora em Lisboa" e "Maria nao mora em Lisboa",
  reason("Onde Maria mora") retorna conflict=True e contradictions não vazio
  contendo os dois conteúdos conflitantes.
- C2: O mesmo ocorre quando a ordem de gravação das duas memórias é invertida.
- C3: Em caso de conflito, answer não apresenta uma das duas memórias como
  fato sem ressalva (traz indicação explícita de conflito/contradição) e
  confidence não fica acima da do caso sem conflito (deve ser estritamente
  menor ou igual, preferencialmente menor que 0.6).
- N1: Com "Maria mora em Lisboa" e "Maria trabalha em Lisboa", não há conflito
  (conflict=False, contradictions=[]), e answer e confidence mantêm o
  comportamento atual.
- N2: Sem evidência recuperada, a resposta continua
  "I don't have enough information to answer confidently." com confidence 0.3.
- N3: As chaves existentes answer, confidence, evidence e memory_retrievals
  continuam presentes com os mesmos tipos.
- N4: Nenhum test_*.py existente é editado; suíte completa, Ruff, Bandit
  (0 achados novos contra a base) e gates de mutação continuam passando.
  Este arquivo não os substitui.

Regra de contradição pré-registrada: duas evidências recuperadas se
contradizem quando, normalizadas (minúsculas, sem acentos, pontuação/espaços
normalizados), uma é igual à outra com um marcador de negação inserido
("nao", "não", "not", "nunca") antes do verbo ou do predicado.

Sonda na base d808c254a150aee1f86f7ee2251f92eaf5754302, CPython 3.11.18,
keyword fallback (FAISS/SentenceTransformers ausentes no lock do CI):
- C1/C2: as duas memórias são recuperadas; answer é
  "Based on 2 relevant memories: " + conteúdo da primeira gravada;
  confidence 0.6; conflict e contradictions ausentes.
- N1: answer "Based on 2 relevant memories: Maria mora em Lisboa",
  confidence 0.6, memory_retrievals 2.
- N2: answer "I don't have enough information to answer confidently.",
  confidence 0.3, evidence [], memory_retrievals 0.

Hipóteses:
- H1: reason já devolve conflict=True quando as duas memórias se contradizem.
  Falsifica se conflict estiver ausente ou for False.
- H2: a ordem de gravação já não altera a detecção. Falsifica se só uma
  ordem sinalizar conflito.
- H3: em conflito, answer já não afirma uma das memórias como fato.
  Falsifica se answer for o texto atual "Based on 2 relevant memories: ...".
- H4: N1 e N2 já preservam answer e confidence atuais. Sobrevive se os
  valores da sonda permanecerem iguais.
"""
from __future__ import annotations

import unittest

from core.constitutional_brain import RealHierarchicalMemory, RealNeuroSymbolicReasoning

POS = "Maria mora em Lisboa"
NEG = "Maria nao mora em Lisboa"
NEG_ACCENT = "Maria não mora em Lisboa"
WORK = "Maria trabalha em Lisboa"
QUESTION = "Onde Maria mora"
EMPTY_ANSWER = "I don't have enough information to answer confidently."
N1_ANSWER = "Based on 2 relevant memories: Maria mora em Lisboa"
N1_CONFIDENCE = 0.6
_CONFLICT_MARKERS = ("conflict", "contradiction", "conflito", "contradição", "contradicao")


def _reason_with(contents):
    memory = RealHierarchicalMemory(":memory:")
    try:
        for content in contents:
            memory.store(content)
        return RealNeuroSymbolicReasoning(memory).reason(QUESTION)
    finally:
        memory.close()


def _contents_in_contradictions(contradictions):
    found = []
    if not isinstance(contradictions, list):
        return found
    for item in contradictions:
        if isinstance(item, str):
            found.append(item)
        elif isinstance(item, (list, tuple)):
            found.extend(part for part in item if isinstance(part, str))
        elif isinstance(item, dict):
            for value in item.values():
                if isinstance(value, str):
                    found.append(value)
                elif isinstance(value, (list, tuple)):
                    found.extend(part for part in value if isinstance(part, str))
    return found


def _assert_conflict_pair(test, result, first, second):
    test.assertIs(result.get("conflict"), True)
    contradictions = result.get("contradictions")
    test.assertIsInstance(contradictions, list)
    test.assertNotEqual(contradictions, [])
    found = _contents_in_contradictions(contradictions)
    test.assertIn(first, found)
    test.assertIn(second, found)


def _assert_existing_keys(test, result):
    test.assertIn("answer", result)
    test.assertIn("confidence", result)
    test.assertIn("evidence", result)
    test.assertIn("memory_retrievals", result)
    test.assertIsInstance(result["answer"], str)
    test.assertIsInstance(result["confidence"], float)
    test.assertIsInstance(result["evidence"], list)
    test.assertIsInstance(result["memory_retrievals"], int)
    test.assertNotIsInstance(result["memory_retrievals"], bool)


class ReasoningContradictionContractTests(unittest.TestCase):
    def test_c1_negation_pair_sets_conflict_and_lists_both_contents(self):
        result = _reason_with([POS, NEG])
        _assert_conflict_pair(self, result, POS, NEG)

    def test_c1_accented_negation_also_conflicts(self):
        result = _reason_with([POS, NEG_ACCENT])
        _assert_conflict_pair(self, result, POS, NEG_ACCENT)

    def test_c2_reversed_store_order_still_conflicts(self):
        result = _reason_with([NEG, POS])
        _assert_conflict_pair(self, result, POS, NEG)

    def test_c3_conflict_answer_is_reserved_and_confidence_not_above_baseline(self):
        baseline = _reason_with([POS, WORK])
        conflicted = _reason_with([POS, NEG])
        answer = conflicted["answer"]
        lowered = answer.lower()
        self.assertTrue(
            any(marker in lowered for marker in _CONFLICT_MARKERS),
            f"answer sem indicação explícita de conflito/contradição: {answer!r}",
        )
        self.assertNotEqual(answer, f"Based on 2 relevant memories: {POS}")
        self.assertNotEqual(answer, f"Based on 2 relevant memories: {NEG}")
        self.assertLessEqual(conflicted["confidence"], baseline["confidence"])
        self.assertLess(conflicted["confidence"], 0.6)

    def test_n1_compatible_memories_keep_current_answer_and_confidence(self):
        result = _reason_with([POS, WORK])
        self.assertIs(result.get("conflict"), False)
        self.assertEqual(result.get("contradictions"), [])
        self.assertEqual(result["answer"], N1_ANSWER)
        self.assertEqual(result["confidence"], N1_CONFIDENCE)
        self.assertEqual(result["memory_retrievals"], 2)
        contents = [item["content"] for item in result["evidence"]]
        self.assertEqual(contents, [POS, WORK])

    def test_n2_empty_retrieval_keeps_insufficient_information(self):
        result = _reason_with([])
        self.assertEqual(result["answer"], EMPTY_ANSWER)
        self.assertEqual(result["confidence"], 0.3)
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["memory_retrievals"], 0)

    def test_n3_existing_keys_keep_types_on_conflict_compatible_and_empty(self):
        for contents in ([POS, NEG], [NEG, POS], [POS, WORK], []):
            with self.subTest(contents=contents):
                result = _reason_with(contents)
                _assert_existing_keys(self, result)


if __name__ == "__main__":
    unittest.main()
