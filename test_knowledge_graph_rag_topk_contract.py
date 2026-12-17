"""Contrato: rag_query recusa top_k inválido antes de contar a consulta ou chamar a memória.

Sonda na base 62c7815b6e6139077aeb62b01c578082dad61e2a, CPython 3.12.3,
RealKnowledgeGraph novo, entidades alpha (0.2) e beta (0.9), query "alpha beta":

- True devolve só beta e incrementa total_queries. False devolve vazio e incrementa.
  Com memória, retrieve recebe o bool.
- -1 corta a cauda (fica beta). -5 e subclasse de int negativa devolvem vazio
  pela fatia, com total_queries 1. Com memória, retrieve recebe o negativo.
- None é fatia aberta: as duas entidades, total_queries 1; retrieve recebe None.
- 1.5, 1.0, 0.0, -0.0, NaN, ±infinito, str, bytes, lista, tupla, dict, Decimal,
  Fraction, np.float64, np.float32 e np.True_ levantam TypeError da fatia
  depois de total_queries += 1. Com memória, retrieve já foi chamado.
- np.int64(2) e np.int32(1) passam pelo __index__ e devolvem entidades.
  np.int64(-3) devolve vazio. O contador sobe nos três.
- 0, 1, 2, 10**6 e subclasse de int não negativa seguem o caminho medido.
  0 devolve entidades vazias, incrementa o contador e ainda chama retrieve.

Hipóteses:
- H1: bool, None e tipo que não é int já eram TypeError "top_k must be an integer"
  antes do contador e da memória. Falsifica se a chamada devolve entidades,
  se total_queries muda ou se retrieve é chamado.
- H2: int negativo, inclusive subclasse, já era ValueError
  "top_k must be non-negative" antes do contador e da memória. Falsifica se
  a fatia devolve uma lista ou se o contador muda.
- H3: np.int64, np.int32 e os demais não-int já eram o TypeError de H1, sem
  efeito. Falsifica se a chamada devolve entidades.
- H4: 0, int positivo, subclasse de int não negativa e 10**6 preservam o
  caminho medido, inclusive retrieve(limit=top_k). Falsifica se um desses
  passa a levantar ou se 0 deixa de chamar a memória.
"""
import math
import unittest
from decimal import Decimal
from fractions import Fraction

import numpy as np
from hypothesis import given, settings, strategies as st

from core.cognitivo.knowledge_graph import RealKnowledgeGraph
from core.constitutional_brain import RealKnowledgeGraph as FacadeKnowledgeGraph


class _Int(int):
    pass


class _Memory:
    def __init__(self):
        self.calls = []

    def retrieve(self, query, limit):
        self.calls.append((query, limit))
        return [{"content": "memory hit", "similarity": 0.4}]


_TYPE_MESSAGE = "top_k must be an integer"
_VALUE_MESSAGE = "top_k must be non-negative"
_QUERY = "alpha beta"

_BAD_TYPE = (
    True,
    False,
    None,
    1.0,
    1.5,
    0.0,
    -0.0,
    float("nan"),
    float("inf"),
    float("-inf"),
    "1",
    "",
    b"1",
    bytearray(b"1"),
    [1],
    (1,),
    {1: 1},
    Decimal("1"),
    Decimal("-1"),
    Fraction(1, 2),
    np.float64(1.25),
    np.float64("nan"),
    np.float64("inf"),
    np.float32(1.25),
    np.int64(2),
    np.int64(-3),
    np.int32(1),
    np.True_,
    np.False_,
)


def _graph(memory=None):
    graph = RealKnowledgeGraph(hierarchical_memory=memory)
    graph.add_entity("alpha", "place", confidence=0.2)
    graph.add_entity("beta", "place", confidence=0.9)
    return graph


class KnowledgeGraphRagTopKContractTests(unittest.TestCase):
    def test_facade_reexports_the_same_graph_class(self):
        self.assertIs(FacadeKnowledgeGraph, RealKnowledgeGraph)

    def test_measured_non_negative_ints_keep_the_ranked_slice(self):
        expected = {
            0: [],
            1: ["beta"],
            2: ["beta", "alpha"],
            10**6: ["beta", "alpha"],
        }
        for top_k, ids in expected.items():
            with self.subTest(top_k=top_k):
                memory = _Memory()
                graph = _graph(memory)
                result = graph.rag_query(_QUERY, top_k=top_k)
                self.assertEqual([entity.id for entity in result["graph_entities"]], ids)
                self.assertEqual(graph.total_queries, 1)
                self.assertEqual(memory.calls, [(_QUERY, top_k)])
                if ids:
                    self.assertGreater(result["confidence"], 0.0)
                else:
                    self.assertAlmostEqual(result["confidence"], 0.2)

        graph = _graph()
        result = graph.rag_query(_QUERY, top_k=_Int(1))
        self.assertEqual([entity.id for entity in result["graph_entities"]], ["beta"])
        self.assertEqual(graph.total_queries, 1)
        self.assertAlmostEqual(result["confidence"], 0.45)

    def test_non_integer_top_k_is_rejected_before_the_counter_and_memory(self):
        for top_k in _BAD_TYPE:
            with self.subTest(top_k=repr(top_k)):
                memory = _Memory()
                graph = _graph(memory)
                with self.assertRaisesRegex(TypeError, _TYPE_MESSAGE):
                    graph.rag_query(_QUERY, top_k=top_k)
                self.assertEqual(graph.total_queries, 0)
                self.assertEqual(memory.calls, [])
                self.assertEqual(set(graph.entity_index), {"alpha", "beta"})

    def test_negative_int_top_k_is_rejected_before_the_counter_and_memory(self):
        for top_k in (-1, -5, _Int(-2), -(10**6)):
            with self.subTest(top_k=repr(top_k)):
                memory = _Memory()
                graph = _graph(memory)
                with self.assertRaisesRegex(ValueError, _VALUE_MESSAGE):
                    graph.rag_query(_QUERY, top_k=top_k)
                self.assertEqual(graph.total_queries, 0)
                self.assertEqual(memory.calls, [])
                self.assertEqual(set(graph.entity_index), {"alpha", "beta"})

    def test_default_top_k_still_returns_both_ranked_entities(self):
        graph = _graph()
        result = graph.rag_query(_QUERY)
        self.assertEqual(
            [entity.id for entity in result["graph_entities"]],
            ["beta", "alpha"],
        )
        self.assertEqual(graph.total_queries, 1)
        self.assertTrue(math.isfinite(result["confidence"]))

    @settings(max_examples=20, deadline=None)
    @given(st.integers(min_value=0, max_value=8))
    def test_generated_non_negative_int_does_not_raise(self, top_k):
        memory = _Memory()
        graph = _graph(memory)
        result = graph.rag_query(_QUERY, top_k=top_k)
        ranked = ["beta", "alpha"]
        self.assertEqual(
            [entity.id for entity in result["graph_entities"]],
            ranked[:top_k],
        )
        self.assertEqual(graph.total_queries, 1)
        self.assertEqual(memory.calls, [(_QUERY, top_k)])

    @settings(max_examples=20, deadline=None)
    @given(st.integers(min_value=-(10**6), max_value=-1))
    def test_generated_negative_int_is_rejected_without_side_effects(self, top_k):
        memory = _Memory()
        graph = _graph(memory)
        with self.assertRaisesRegex(ValueError, _VALUE_MESSAGE):
            graph.rag_query(_QUERY, top_k=top_k)
        self.assertEqual(graph.total_queries, 0)
        self.assertEqual(memory.calls, [])


if __name__ == "__main__":
    unittest.main()
