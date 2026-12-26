"""Contrato: top_k e limit inválidos são recusados sem efeito colateral.

Sonda na base ``1fb7f8f764861e16efd8d582e8af651f7842770c``, CPython 3.11.18,
produção ainda a da base. Query ``discover new knowledge``, candidatos
``[1, 2, 3]``. ``goal_gated_retrieval`` incrementa
``total_goal_gated_retrievals`` e popula ``goal_memory_relevance`` antes de
fatiar:

- ``-1`` devolve todos os itens menos o último; ``-10`` devolve ``[]``.
- ``True`` trata como ``1``; ``False`` trata como ``0``.
- ``1.5`` e ``"2"`` mutam o estado e levantam ``TypeError`` da fatia.
- ``None`` é fatia aberta e devolve os três ids, com o contador em 1.
- ``0``, ``1``, ``2`` e o default ``10`` seguem o caminho já medido;
  ``top_k=0`` devolve ``[]`` e ainda incrementa o contador.

``get_goal_aligned_memories`` não valida ``limit``:

- com goal presente, ``-1`` corta a cauda, ``True``/``False`` viram ``1``/``0``,
  ``None`` é fatia aberta, e ``1.5``/``"2"`` levantam ``TypeError`` da fatia;
- com goal ausente, qualquer ``limit`` inválido devolve ``[]`` em silêncio.

Hipóteses:
- H1: ``top_k`` e ``limit`` bool, não-int, ``None`` e negativo já eram
  ``ValueError`` na entrada. Falsifica se a chamada devolve lista, se o
  tipo da exceção é outro, ou se o estado muda.
- H2: bool já era recusado, apesar de ser subclasse de ``int``. Falsifica
  se ``True`` ou ``False`` devolvem lista.
- H3: ``limit`` inválido com goal ausente já era ``ValueError``. Falsifica
  se a chamada devolve ``[]``.
- H4: ``0``, ``1``, ``2`` e o default preservam o caminho medido, inclusive
  o incremento de ``total_goal_gated_retrievals`` com ``top_k=0``. Falsifica
  se passam a levantar ou se ``0`` deixa de contar.
"""
import contextlib
import copy
import io
import unittest

from hypothesis import given, settings, strategies as st

from core.goal_conditioned_retrieval import (
    GoalRelevanceScore,
    RealGoalConditionedRetrieval,
)

_TOP_K_MESSAGE = "top_k deve ser inteiro >= 0"
_LIMIT_MESSAGE = "limit deve ser inteiro >= 0"
_BAD = (-1, -10, True, False, 1.5, "2", None)
_QUERY = "discover new knowledge"
_CANDIDATES = [1, 2, 3]


def _retriever():
    with contextlib.redirect_stdout(io.StringIO()):
        return RealGoalConditionedRetrieval()


def _snapshot(retriever):
    return {
        "total": retriever.total_goal_gated_retrievals,
        "avg": retriever.avg_relevance_boost,
        "cache": copy.deepcopy(retriever.goal_memory_relevance),
    }


def _seed_aligned(retriever):
    retriever.goal_memory_relevance["g"] = [
        GoalRelevanceScore(1, "g", 0.95, "conflicts", ""),
        GoalRelevanceScore(2, "g", 0.6, "supports", ""),
        GoalRelevanceScore(3, "g", 0.8, "supports", ""),
        GoalRelevanceScore(4, "g", 0.7, "neutral", ""),
    ]


class GoalConditionedRetrievalLimitsContractTests(unittest.TestCase):
    def test_valid_top_k_keeps_ranked_slice_and_counts_zero(self):
        expected = {
            0: [],
            1: [1],
            2: [1, 2],
        }
        for top_k, ids in expected.items():
            with self.subTest(top_k=top_k):
                retriever = _retriever()
                result = retriever.goal_gated_retrieval(
                    _QUERY, _CANDIDATES, top_k=top_k
                )
                self.assertEqual(result, ids)
                self.assertEqual(retriever.total_goal_gated_retrievals, 1)
                self.assertIn("learn", retriever.goal_memory_relevance)

        retriever = _retriever()
        result = retriever.goal_gated_retrieval(_QUERY, _CANDIDATES)
        self.assertEqual(result, [1, 2, 3])
        self.assertEqual(retriever.total_goal_gated_retrievals, 1)

    def test_invalid_top_k_is_rejected_without_side_effects(self):
        for top_k in _BAD:
            with self.subTest(top_k=repr(top_k)):
                retriever = _retriever()
                before = _snapshot(retriever)
                with self.assertRaises(ValueError) as raised:
                    retriever.goal_gated_retrieval(
                        _QUERY, _CANDIDATES, top_k=top_k
                    )
                self.assertEqual(str(raised.exception), _TOP_K_MESSAGE)
                self.assertEqual(_snapshot(retriever), before)

    def test_valid_limit_keeps_aligned_slice(self):
        retriever = _retriever()
        _seed_aligned(retriever)
        self.assertEqual(retriever.get_goal_aligned_memories("g"), [3, 2])
        self.assertEqual(retriever.get_goal_aligned_memories("g", limit=0), [])
        self.assertEqual(retriever.get_goal_aligned_memories("g", limit=1), [3])
        self.assertEqual(retriever.get_goal_aligned_memories("g", limit=2), [3, 2])
        self.assertEqual(retriever.get_goal_aligned_memories("missing"), [])
        self.assertEqual(
            retriever.get_goal_aligned_memories("missing", limit=0), []
        )

    def test_invalid_limit_is_rejected_without_side_effects(self):
        for limit in _BAD:
            with self.subTest(limit=repr(limit), goal="present"):
                retriever = _retriever()
                _seed_aligned(retriever)
                before = _snapshot(retriever)
                with self.assertRaises(ValueError) as raised:
                    retriever.get_goal_aligned_memories("g", limit=limit)
                self.assertEqual(str(raised.exception), _LIMIT_MESSAGE)
                self.assertEqual(_snapshot(retriever), before)

            with self.subTest(limit=repr(limit), goal="missing"):
                retriever = _retriever()
                before = _snapshot(retriever)
                with self.assertRaises(ValueError) as raised:
                    retriever.get_goal_aligned_memories("missing", limit=limit)
                self.assertEqual(str(raised.exception), _LIMIT_MESSAGE)
                self.assertEqual(_snapshot(retriever), before)

    @settings(max_examples=20, deadline=None)
    @given(st.integers(min_value=0, max_value=8))
    def test_generated_non_negative_top_k_does_not_raise(self, top_k):
        retriever = _retriever()
        result = retriever.goal_gated_retrieval(
            _QUERY, _CANDIDATES, top_k=top_k
        )
        self.assertEqual(result, [1, 2, 3][:top_k])
        self.assertEqual(retriever.total_goal_gated_retrievals, 1)

    @settings(max_examples=20, deadline=None)
    @given(st.integers(min_value=-(10**6), max_value=-1))
    def test_generated_negative_top_k_is_rejected_without_side_effects(self, top_k):
        retriever = _retriever()
        before = _snapshot(retriever)
        with self.assertRaises(ValueError) as raised:
            retriever.goal_gated_retrieval(_QUERY, _CANDIDATES, top_k=top_k)
        self.assertEqual(str(raised.exception), _TOP_K_MESSAGE)
        self.assertEqual(_snapshot(retriever), before)

    @settings(max_examples=20, deadline=None)
    @given(st.integers(min_value=0, max_value=8))
    def test_generated_non_negative_limit_does_not_raise(self, limit):
        retriever = _retriever()
        _seed_aligned(retriever)
        result = retriever.get_goal_aligned_memories("g", limit=limit)
        self.assertEqual(result, [3, 2][:limit])

    @settings(max_examples=20, deadline=None)
    @given(st.integers(min_value=-(10**6), max_value=-1))
    def test_generated_negative_limit_is_rejected_without_side_effects(self, limit):
        retriever = _retriever()
        _seed_aligned(retriever)
        before = _snapshot(retriever)
        with self.assertRaises(ValueError) as raised:
            retriever.get_goal_aligned_memories("g", limit=limit)
        self.assertEqual(str(raised.exception), _LIMIT_MESSAGE)
        self.assertEqual(_snapshot(retriever), before)

        retriever = _retriever()
        before = _snapshot(retriever)
        with self.assertRaises(ValueError) as raised:
            retriever.get_goal_aligned_memories("missing", limit=limit)
        self.assertEqual(str(raised.exception), _LIMIT_MESSAGE)
        self.assertEqual(_snapshot(retriever), before)


if __name__ == "__main__":
    unittest.main()
