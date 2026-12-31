"""Contrato: add_entity e add_relation recusam confidence inválido antes de gravar.

Sonda na base ``5ed0741c8e28f3a82abb0254b6aab8b28da3f6a8``, CPython 3.11.18,
produção ainda a da base. ``RealKnowledgeGraph.add_entity`` e ``add_relation``
gravam ``confidence`` sem guarda. Sem ``temporal_store``, ``add_relation``
ainda auto-cria extremos com ``0.5``.

- default, ``0.9``, ``0``, ``1``, ``0.0``, ``1.0``, ``0.4`` e ``0.2`` gravam.
- ``True``/``False``, NaN, ±infinito, fora de ``[0, 1]``, ``\"0.9\"``,
  ``None``, lista, ``Decimal``, ``numpy.int64`` e ``numpy.True_`` gravam.
- ``numpy.float64`` finito em ``[0, 1]`` grava.
- overwrite ``0.9`` → ``0.3`` atualiza no lugar.
- com store, ``confidence=True`` já é ``ValueError`` e o grafo fica vazio.

Hipóteses:
- H1: confidence inválido já era ``ValueError`` antes de gravar. Falsifica
  se a chamada devolve ou se o índice cresce.
- H2: bool já era recusado, apesar de ser subclasse de ``int``. Falsifica
  se ``True`` ou ``False`` gravam.
- H3: NaN, ±infinito, fora de ``[0, 1]``, ``str``, ``None``, recipientes,
  ``Decimal``, ``numpy.int64`` e ``numpy.True_`` já eram recusados.
  Falsifica se qualquer um desses grava.
- H4: default, ``0``, ``1``, ``0.0``, ``1.0``, ``0.4``, ``0.9``, overwrite,
  subclasse de ``int`` em ``{0, 1}`` e ``numpy.float64`` finito em
  ``[0, 1]`` preservam o caminho medido. Falsifica se passam a levantar
  ou se ``0``/``1`` deixam de ser ``int``.
"""
from __future__ import annotations

import re
import unittest
from decimal import Decimal

import numpy as np
from hypothesis import assume, given, settings, strategies as st

from core.cognitivo.knowledge_graph import RealKnowledgeGraph
from core.constitutional_brain import RealKnowledgeGraph as FacadeKnowledgeGraph
from core.temporal_facts import TemporalFactStore

_FINITE = "confidence deve ser um número finito"
_RANGE = "confidence deve estar em [0, 1]"
_FINITE_RE = re.escape(_FINITE)
_RANGE_RE = re.escape(_RANGE)
_BAD_FINITE = (
    True,
    False,
    float("nan"),
    float("inf"),
    float("-inf"),
    "0.9",
    None,
    [0.9],
    Decimal("0.9"),
    np.int64(1),
    np.True_,
    np.float64("nan"),
)
_BAD_RANGE = (-0.1, 1.1, 2.0)


class _Int(int):
    pass


def _graph(**kwargs):
    return RealKnowledgeGraph(**kwargs)


class KnowledgeGraphConfidenceContractTests(unittest.TestCase):
    def test_facade_reexports_the_same_graph_class(self):
        self.assertIs(FacadeKnowledgeGraph, RealKnowledgeGraph)

    def test_valid_confidence_keeps_measured_entity_values(self):
        cases = (
            ({}, 0.9, float),
            ({"confidence": 0.9}, 0.9, float),
            ({"confidence": 0}, 0, int),
            ({"confidence": 1}, 1, int),
            ({"confidence": 0.0}, 0.0, float),
            ({"confidence": 1.0}, 1.0, float),
            ({"confidence": 0.4}, 0.4, float),
            ({"confidence": 0.2}, 0.2, float),
        )
        for kwargs, expected, expected_type in cases:
            with self.subTest(kwargs=kwargs):
                graph = _graph()
                entity = graph.add_entity("a", "t", **kwargs)
                self.assertEqual(entity.confidence, expected)
                self.assertIs(type(entity.confidence), expected_type)
                self.assertIs(graph.entity_index["a"], entity)
                self.assertEqual(graph.total_entities, 1)

    def test_overwrite_with_valid_confidence_updates_in_place(self):
        graph = _graph()
        graph.add_entity("n1", "person", confidence=0.9)
        updated = graph.add_entity("n1", "project", confidence=0.3)
        self.assertEqual(updated.type, "project")
        self.assertEqual(updated.confidence, 0.3)
        self.assertEqual(graph.total_entities, 1)
        self.assertAlmostEqual(graph.get_statistics()["avg_entity_confidence"], 0.3)

    def test_default_relation_auto_creates_endpoints(self):
        graph = _graph()
        relation = graph.add_relation("s", "p", "o")
        self.assertEqual(relation.confidence, 0.9)
        self.assertEqual(graph.entity_index["s"].confidence, 0.5)
        self.assertEqual(graph.entity_index["o"].confidence, 0.5)
        self.assertEqual(graph.total_relations, 1)
        self.assertEqual(graph.total_entities, 2)

    def test_int_subclass_zero_and_one_still_store(self):
        graph = _graph()
        entity = graph.add_entity("a", "t", confidence=_Int(1))
        self.assertEqual(entity.confidence, 1)
        relation = graph.add_relation("s", "p", "o", confidence=_Int(0))
        self.assertEqual(relation.confidence, 0)

    def test_numpy_float64_in_unit_interval_still_stores(self):
        graph = _graph()
        entity = graph.add_entity("a", "t", confidence=np.float64(0.9))
        self.assertEqual(float(entity.confidence), 0.9)
        relation = graph.add_relation("s", "p", "o", confidence=np.float64(0.0))
        self.assertEqual(float(relation.confidence), 0.0)

    @settings(max_examples=25, deadline=None)
    @given(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
    def test_generated_unit_interval_confidence_is_kept(self, confidence):
        graph = _graph()
        entity = graph.add_entity("a", "t", confidence=confidence)
        self.assertEqual(entity.confidence, confidence)
        self.assertEqual(graph.total_entities, 1)

    def test_extract_and_add_from_text_keeps_declared_confidence(self):
        graph = _graph()
        added = graph.extract_and_add_from_text("Alice is a person. Rain causes floods.")
        self.assertEqual(added, {"entities_added": 1, "relations_added": 1})
        self.assertEqual(graph.find_entity("alice").confidence, 0.6)
        relations = graph.find_relations(source_id="rain")
        self.assertEqual(len(relations), 1)
        self.assertEqual(relations[0].confidence, 0.7)

    def test_temporal_store_valid_confidence_still_writes(self):
        store = TemporalFactStore()
        graph = _graph(temporal_store=store)
        relation = graph.add_relation("Maria", "mora_em", "Lisboa", confidence=0.7)
        self.assertEqual(relation.confidence, 0.7)
        facts = store.facts_as_of(relation.timestamp)
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0].confidence, 0.7)
        self.assertEqual(graph.total_relations, 1)

    def test_invalid_entity_confidence_is_rejected_before_write(self):
        for bad in _BAD_FINITE:
            with self.subTest(confidence=repr(bad)):
                graph = _graph()
                with self.assertRaisesRegex(ValueError, _FINITE_RE):
                    graph.add_entity("a", "t", confidence=bad)
                self.assertEqual(graph.entity_index, {})
                self.assertEqual(graph.total_entities, 0)
        for bad in _BAD_RANGE:
            with self.subTest(confidence=repr(bad)):
                graph = _graph()
                with self.assertRaisesRegex(ValueError, _RANGE_RE):
                    graph.add_entity("a", "t", confidence=bad)
                self.assertEqual(graph.entity_index, {})
                self.assertEqual(graph.total_entities, 0)

    def test_invalid_relation_confidence_is_rejected_before_autocreate(self):
        for bad in _BAD_FINITE:
            with self.subTest(confidence=repr(bad)):
                graph = _graph()
                with self.assertRaisesRegex(ValueError, _FINITE_RE):
                    graph.add_relation("s", "p", "o", confidence=bad)
                self.assertEqual(graph.entity_index, {})
                self.assertEqual(graph.relation_index, {})
                self.assertEqual(graph.total_entities, 0)
                self.assertEqual(graph.total_relations, 0)
        for bad in _BAD_RANGE:
            with self.subTest(confidence=repr(bad)):
                graph = _graph()
                with self.assertRaisesRegex(ValueError, _RANGE_RE):
                    graph.add_relation("s", "p", "o", confidence=bad)
                self.assertEqual(graph.entity_index, {})
                self.assertEqual(graph.total_relations, 0)

    def test_invalid_overwrite_preserves_previous_entity(self):
        graph = _graph()
        original = graph.add_entity("n1", "person", confidence=0.9)
        with self.assertRaisesRegex(ValueError, _FINITE_RE):
            graph.add_entity("n1", "project", confidence=True)
        self.assertIs(graph.entity_index["n1"], original)
        self.assertEqual(original.type, "person")
        self.assertEqual(original.confidence, 0.9)
        self.assertEqual(graph.total_entities, 1)
        with self.assertRaisesRegex(ValueError, _RANGE_RE):
            graph.add_entity("n1", "project", confidence=1.1)
        self.assertEqual(graph.find_entity("n1").type, "person")
        self.assertEqual(graph.find_entity("n1").confidence, 0.9)

    def test_temporal_store_invalid_confidence_still_does_not_mutate(self):
        store = TemporalFactStore()
        graph = _graph(temporal_store=store)
        before = store.export_snapshot()
        with self.assertRaises(ValueError):
            graph.add_relation("Maria", "mora_em", "Lisboa", confidence=True)
        self.assertEqual(store.export_snapshot(), before)
        self.assertEqual(graph.entity_index, {})
        self.assertEqual(graph.total_relations, 0)

    @settings(max_examples=25, deadline=None)
    @given(
        st.one_of(
            st.floats(max_value=-1e-12, allow_nan=False, allow_infinity=False),
            st.floats(min_value=1.0 + 1e-12, allow_nan=False, allow_infinity=False),
        )
    )
    def test_generated_out_of_range_confidence_is_rejected(self, confidence):
        assume(confidence < 0.0 or confidence > 1.0)
        graph = _graph()
        with self.assertRaisesRegex(ValueError, _RANGE_RE):
            graph.add_entity("a", "t", confidence=confidence)
        self.assertEqual(graph.entity_index, {})
        self.assertEqual(graph.total_entities, 0)


if __name__ == "__main__":
    unittest.main()
