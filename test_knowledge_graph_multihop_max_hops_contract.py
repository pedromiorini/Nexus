"""Contrato: multihop_query recusa max_hops inválido antes de contar a consulta.

Sonda na base ``7eba22fcc3a1b0ae3c09bba21f10d7dce649b815``, CPython 3.11.18,
produção ainda a da base. ``rag_query`` já recusa ``top_k`` bool, não ``int``
ou negativo antes de incrementar ``total_queries``. ``multihop_query``
incrementa ``total_queries`` e ``total_multihop_queries`` e só depois compara
``hops > max_hops``. Endpoint ausente devolve o vazio padrão sem olhar
``max_hops``. Fixture: ``a --next--> b --next--> c``.

- default, ``2``, ``3`` devolvem o caminho; ``0`` e ``1`` cortam com ``hops=2``.
- ``True``/``False``, ``-1``, float, NaN, ±infinito, ``Decimal``,
  ``numpy.int64``, ``numpy.float64`` e ``numpy.True_`` consultam e sobem os
  contadores. ``str``, ``None`` e lista levantam ``TypeError`` da comparação
  depois dos contadores.
- endpoint ausente com ``True``, ``-1``, ``None`` ou NaN devolve o vazio
  padrão e sobe os contadores.
- self-path com ``max_hops=0`` e subclasse de ``int`` ``2`` preservam o
  caminho medido.

Hipóteses:
- H1: ``max_hops`` inválido já era recusado antes dos contadores. Falsifica
  se a chamada devolve ``QueryResult``, se os contadores sobem, ou se o
  ``TypeError`` só aparece na comparação ``>``.
- H2: bool já era recusado, apesar de ser subclasse de ``int``. Falsifica
  se ``True`` ou ``False`` devolvem ``QueryResult``.
- H3: NaN, ±infinito, negativo, float, ``str``, ``None``, recipientes,
  ``Decimal``, ``numpy.int64``, ``numpy.float64`` e ``numpy.True_`` já eram
  recusados. Falsifica se qualquer um desses devolve ``QueryResult``.
- H4: default, ``0``, ``1``, ``2``, ``3``, ``10**6`` e subclasse de ``int``
  não negativa preservam o caminho medido. Falsifica se passam a levantar.
- H5: endpoint ausente já recusava ``max_hops`` inválido. Falsifica se
  ``True``, ``-1``, ``None`` ou NaN ainda devolvem o vazio padrão.
"""
from __future__ import annotations

import sys
import unittest
from decimal import Decimal
from unittest.mock import patch

import numpy as np
from hypothesis import given, settings, strategies as st

from core.cognitivo.knowledge_graph import RealKnowledgeGraph
from core.constitutional_brain import QueryResult
from core.constitutional_brain import RealKnowledgeGraph as FacadeKnowledgeGraph

_TYPE = "max_hops must be an integer"
_NEGATIVE = "max_hops must be non-negative"
_EMPTY = QueryResult([], [], "", 0.0, 0)
_BAD_TYPE = (
    True,
    False,
    None,
    1.0,
    1.5,
    0.0,
    float("nan"),
    float("inf"),
    float("-inf"),
    "2",
    [2],
    Decimal("2"),
    np.int64(2),
    np.float64(2.0),
    np.True_,
)
_BAD_NEGATIVE = (-1, -5)


class _Int(int):
    pass


_BAD_NEGATIVE_SUB = (_Int(-1),)


def _chain(graph):
    graph.add_relation("a", "next", "b")
    graph.add_relation("b", "next", "c")
    return graph


def _nx_graph():
    graph = RealKnowledgeGraph()
    if graph.nx is None:
        raise unittest.SkipTest("networkx opcional ausente")
    return _chain(graph)


def _fallback_graph():
    with patch.dict(sys.modules, {"networkx": None}):
        graph = RealKnowledgeGraph()
    if graph.nx is not None:
        raise AssertionError("fallback ainda carregou networkx")
    return _chain(graph)


class KnowledgeGraphMultihopMaxHopsContractMixin:
    def make_graph(self):
        raise NotImplementedError

    def test_facade_reexports_the_same_graph_class(self):
        self.assertIs(FacadeKnowledgeGraph, RealKnowledgeGraph)

    def test_measured_non_negative_ints_keep_the_two_hop_path(self):
        for max_hops, expect_path in (
            (2, True),
            (3, True),
            (10**6, True),
            (0, False),
            (1, False),
        ):
            with self.subTest(max_hops=max_hops):
                graph = self.make_graph()
                result = graph.multihop_query("a", "c", max_hops=max_hops)
                if expect_path:
                    self.assertEqual(result.paths, [["a", "b", "c"]])
                    self.assertEqual(result.hops, 2)
                else:
                    self.assertEqual(result, QueryResult([], [], "", 0.0, 2))
                self.assertEqual(graph.total_queries, 1)
                self.assertEqual(graph.total_multihop_queries, 1)

        graph = self.make_graph()
        result = graph.multihop_query("a", "c")
        self.assertEqual(result.paths, [["a", "b", "c"]])
        self.assertEqual(result.hops, 2)
        self.assertEqual(graph.total_queries, 1)
        self.assertEqual(graph.total_multihop_queries, 1)

        graph = self.make_graph()
        result = graph.multihop_query("a", "c", max_hops=_Int(2))
        self.assertEqual(result.paths, [["a", "b", "c"]])
        graph = self.make_graph()
        result = graph.multihop_query("a", "c", max_hops=_Int(0))
        self.assertEqual(result, QueryResult([], [], "", 0.0, 2))

    def test_self_path_with_zero_budget_is_preserved(self):
        graph = self.make_graph()
        graph.add_entity("known", "person", confidence=0.9)
        result = graph.multihop_query("known", "known", max_hops=0)
        self.assertEqual(result.paths, [["known"]])
        self.assertEqual(result.hops, 0)
        self.assertEqual(graph.total_queries, 1)
        self.assertEqual(graph.total_multihop_queries, 1)

    def test_missing_endpoint_with_valid_budget_keeps_the_empty_result(self):
        graph = self.make_graph()
        graph.add_entity("known", "person")
        for max_hops in (0, 3):
            with self.subTest(max_hops=max_hops):
                before_q = graph.total_queries
                before_m = graph.total_multihop_queries
                result = graph.multihop_query("missing", "known", max_hops=max_hops)
                self.assertEqual(result, _EMPTY)
                self.assertEqual(graph.total_queries, before_q + 1)
                self.assertEqual(graph.total_multihop_queries, before_m + 1)

    def test_disconnected_endpoints_keep_the_standard_empty_result(self):
        graph = self.make_graph()
        graph.add_entity("solo", "person")
        result = graph.multihop_query("a", "solo")
        self.assertEqual(result, _EMPTY)
        self.assertEqual(graph.total_queries, 1)
        self.assertEqual(graph.total_multihop_queries, 1)

    def test_invalid_type_max_hops_is_rejected_before_the_counters(self):
        for max_hops in _BAD_TYPE:
            with self.subTest(max_hops=repr(max_hops)):
                graph = self.make_graph()
                with self.assertRaisesRegex(TypeError, _TYPE):
                    graph.multihop_query("a", "c", max_hops=max_hops)
                self.assertEqual(graph.total_queries, 0)
                self.assertEqual(graph.total_multihop_queries, 0)
                self.assertEqual(set(graph.entity_index), {"a", "b", "c"})

    def test_negative_int_max_hops_is_rejected_before_the_counters(self):
        for max_hops in _BAD_NEGATIVE + _BAD_NEGATIVE_SUB:
            with self.subTest(max_hops=repr(max_hops)):
                graph = self.make_graph()
                with self.assertRaisesRegex(ValueError, _NEGATIVE):
                    graph.multihop_query("a", "c", max_hops=max_hops)
                self.assertEqual(graph.total_queries, 0)
                self.assertEqual(graph.total_multihop_queries, 0)

    def test_missing_endpoint_still_rejects_invalid_max_hops(self):
        graph = self.make_graph()
        graph.add_entity("known", "person")
        for max_hops, error, message in (
            (True, TypeError, _TYPE),
            (None, TypeError, _TYPE),
            (float("nan"), TypeError, _TYPE),
            (-1, ValueError, _NEGATIVE),
        ):
            with self.subTest(max_hops=repr(max_hops)):
                with self.assertRaisesRegex(error, message):
                    graph.multihop_query("missing", "known", max_hops=max_hops)
                self.assertEqual(graph.total_queries, 0)
                self.assertEqual(graph.total_multihop_queries, 0)

    def test_rejection_does_not_block_a_later_valid_query(self):
        graph = self.make_graph()
        with self.assertRaises(TypeError):
            graph.multihop_query("a", "c", max_hops=True)
        result = graph.multihop_query("a", "c", max_hops=2)
        self.assertEqual(result.paths, [["a", "b", "c"]])
        self.assertEqual(graph.total_queries, 1)
        self.assertEqual(graph.total_multihop_queries, 1)

    def test_rag_query_still_rejects_bool_top_k(self):
        graph = self.make_graph()
        with self.assertRaisesRegex(TypeError, "top_k must be an integer"):
            graph.rag_query("a", top_k=True)
        self.assertEqual(graph.total_queries, 0)

class KnowledgeGraphMultihopMaxHopsNetworkXTests(
    KnowledgeGraphMultihopMaxHopsContractMixin, unittest.TestCase
):
    def make_graph(self):
        return _nx_graph()


class KnowledgeGraphMultihopMaxHopsFallbackTests(
    KnowledgeGraphMultihopMaxHopsContractMixin, unittest.TestCase
):
    def make_graph(self):
        return _fallback_graph()


class KnowledgeGraphMultihopMaxHopsHypothesisTests(unittest.TestCase):
    def _backends(self):
        backends = [("fallback", _fallback_graph)]
        probe = RealKnowledgeGraph()
        if probe.nx is not None:
            backends.append(("networkx", _nx_graph))
        return backends

    @settings(max_examples=20, deadline=None)
    @given(st.integers(min_value=2, max_value=8))
    def test_generated_budget_at_least_two_keeps_the_path(self, max_hops):
        for _name, factory in self._backends():
            graph = factory()
            result = graph.multihop_query("a", "c", max_hops=max_hops)
            self.assertEqual(result.paths, [["a", "b", "c"]])
            self.assertEqual(result.hops, 2)
            self.assertEqual(graph.total_queries, 1)

    @settings(max_examples=10, deadline=None)
    @given(st.integers(min_value=0, max_value=1))
    def test_generated_budget_below_two_reports_shortest_hops(self, max_hops):
        for _name, factory in self._backends():
            graph = factory()
            result = graph.multihop_query("a", "c", max_hops=max_hops)
            self.assertEqual(result, QueryResult([], [], "", 0.0, 2))
            self.assertEqual(graph.total_queries, 1)

    @settings(max_examples=15, deadline=None)
    @given(st.integers(min_value=-(10**6), max_value=-1))
    def test_generated_negative_int_is_rejected_without_side_effects(self, max_hops):
        for _name, factory in self._backends():
            graph = factory()
            with self.assertRaisesRegex(ValueError, _NEGATIVE):
                graph.multihop_query("a", "c", max_hops=max_hops)
            self.assertEqual(graph.total_queries, 0)
            self.assertEqual(graph.total_multihop_queries, 0)


if __name__ == "__main__":
    unittest.main()
