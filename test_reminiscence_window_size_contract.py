"""Contrato: cluster_memories_temporally recusa window_size inválido antes de agrupar.

Sonda na base ``f9219e64f5dfb03d881e78efc587c12e60e6a0d2``, CPython 3.11.18,
produção ainda a da base. ``RealReminiscenceBumpClustering.cluster_memories_temporally``
com memórias ``[(1, 0.0), (2, 5.0), (3, 20.0)]``:

- default e ``10.0`` agrupam; ``0`` e ``0.0`` separam timestamps distintos.
- ``True``/``False`` agrupam como ``1``/``0``.
- ``-1``, ``-0.1``, NaN e ``-inf`` separam cada memória; ``+inf`` junta todas.
- ``\"10\"``, ``None`` e lista levantam ``TypeError`` da comparação, sem gravar
  clusters novos; lista vazia com esses valores devolve ``{}`` e preserva o
  estado anterior.
- ``Decimal("10")``, ``numpy.float64(10.0)`` e ``numpy.int64(10)`` agrupam;
  ``numpy.True_`` agrupa como verdadeiro.

Hipóteses:
- H1: window_size inválido já era ``ValueError``
  ``window_size deve ser um número finito >= 0`` antes de ordenar ou gravar.
  Falsifica se a chamada devolve clusters, se o estado muda ou se a mensagem
  é outra.
- H2: bool já era recusado, apesar de ser subclasse de ``int``. Falsifica
  se ``True`` ou ``False`` agrupam.
- H3: NaN, ±infinito, negativo, ``str``, ``None`` e recipientes já eram
  recusados mesmo com lista vazia. Falsifica se a lista vazia devolve ``{}``
  ou se o ``TypeError`` da comparação ocorre só quando há memória.
- H4: default, ``0``, ``0.0``, ``10``, ``10.0`` e o caso ``window_size=10.0``
  do contrato de extração preservam o agrupamento medido. Falsifica se
  passam a levantar ou se os períodos mudam.
"""
from __future__ import annotations

import math
import unittest
from decimal import Decimal

import numpy as np
from hypothesis import given, settings, strategies as st

from core.constitutional_brain import (
    RealReminiscenceBumpClustering as FacadeClustering,
)
from core.reminiscence_bump import RealReminiscenceBumpClustering

_MESSAGE = "window_size deve ser um número finito >= 0"
_MEMORIES = [(1, 0.0), (2, 5.0), (3, 20.0)]
_BAD = (
    True,
    False,
    -1,
    -0.1,
    float("nan"),
    float("inf"),
    float("-inf"),
    "10",
    None,
    [10],
    Decimal("10"),
    np.int64(10),
    np.True_,
    np.float64("nan"),
)


def _cluster(window_size=...):
    clustering = RealReminiscenceBumpClustering()
    if window_size is ...:
        return clustering, clustering.cluster_memories_temporally(_MEMORIES)
    return clustering, clustering.cluster_memories_temporally(
        _MEMORIES, window_size=window_size
    )


class ReminiscenceWindowSizeContractTests(unittest.TestCase):
    def test_facade_reexports_the_same_clustering_class(self):
        self.assertIs(FacadeClustering, RealReminiscenceBumpClustering)

    def test_valid_window_size_keeps_measured_clusters(self):
        clustering, default_clusters = _cluster()
        self.assertEqual(default_clusters, {"period_0": [1, 2, 3]})
        self.assertEqual(clustering.avg_cluster_density, 3.0)

        clustering, ten = _cluster(10.0)
        self.assertEqual(ten, {"period_0": [1, 2], "period_1": [3]})
        self.assertEqual(clustering.avg_cluster_density, 1.5)

        for window_size in (0, 0.0, 10, 10.0):
            with self.subTest(window_size=window_size):
                _, clusters = _cluster(window_size)
                if window_size in (0, 0.0):
                    self.assertEqual(
                        clusters,
                        {"period_0": [1], "period_1": [2], "period_2": [3]},
                    )
                else:
                    self.assertEqual(clusters, {"period_0": [1, 2], "period_1": [3]})

        clustering = RealReminiscenceBumpClustering()
        extraction_case = clustering.cluster_memories_temporally(
            [(4, 12.0), (2, 6.0), (1, 0.0), (3, 12.0), (5, 22.0)],
            window_size=10.0,
        )
        self.assertEqual(extraction_case, {"period_0": [1, 2], "period_1": [4, 3, 5]})
        self.assertEqual(clustering.avg_cluster_density, 2.5)

    def test_empty_list_with_valid_window_keeps_prior_state(self):
        clustering = RealReminiscenceBumpClustering()
        clustering.cluster_memories_temporally([(1, 0.0), (2, 20.0)], window_size=10.0)
        prior = clustering.temporal_clusters
        prior_density = clustering.avg_cluster_density
        self.assertEqual(clustering.cluster_memories_temporally([]), {})
        self.assertIs(clustering.temporal_clusters, prior)
        self.assertEqual(clustering.avg_cluster_density, prior_density)

    def test_invalid_window_size_is_rejected_before_cluster_write(self):
        for window_size in _BAD:
            with self.subTest(window_size=repr(window_size)):
                clustering = RealReminiscenceBumpClustering()
                clustering.temporal_clusters = {"keep": [9]}
                clustering.avg_cluster_density = 9.0
                with self.assertRaises(ValueError) as raised:
                    clustering.cluster_memories_temporally(
                        _MEMORIES, window_size=window_size
                    )
                self.assertEqual(str(raised.exception), _MESSAGE)
                self.assertEqual(clustering.temporal_clusters, {"keep": [9]})
                self.assertEqual(clustering.avg_cluster_density, 9.0)

                empty = RealReminiscenceBumpClustering()
                empty.temporal_clusters = {"keep": [9]}
                empty.avg_cluster_density = 9.0
                with self.assertRaises(ValueError) as raised:
                    empty.cluster_memories_temporally([], window_size=window_size)
                self.assertEqual(str(raised.exception), _MESSAGE)
                self.assertEqual(empty.temporal_clusters, {"keep": [9]})
                self.assertEqual(empty.avg_cluster_density, 9.0)

    def test_int_subclass_zero_and_positive_still_cluster(self):
        class Width(int):
            pass

        _, zero = _cluster(Width(0))
        self.assertEqual(zero, {"period_0": [1], "period_1": [2], "period_2": [3]})
        _, ten = _cluster(Width(10))
        self.assertEqual(ten, {"period_0": [1, 2], "period_1": [3]})

    def test_numpy_float64_non_negative_still_clusters(self):
        _, clusters = _cluster(np.float64(10.0))
        self.assertEqual(clusters, {"period_0": [1, 2], "period_1": [3]})

    @settings(max_examples=20, deadline=None)
    @given(
        st.floats(min_value=0.0, max_value=1.0e6, allow_nan=False, allow_infinity=False)
    )
    def test_generated_non_negative_window_is_kept(self, window_size):
        clustering, clusters = _cluster(window_size)
        self.assertTrue(clusters)
        self.assertIs(clustering.temporal_clusters, clusters)
        self.assertTrue(math.isfinite(window_size))
        self.assertGreaterEqual(window_size, 0.0)

    @settings(max_examples=20, deadline=None)
    @given(st.floats(max_value=-1e-12, allow_nan=False, allow_infinity=False))
    def test_generated_negative_window_is_rejected(self, window_size):
        clustering = RealReminiscenceBumpClustering()
        with self.assertRaises(ValueError) as raised:
            clustering.cluster_memories_temporally(_MEMORIES, window_size=window_size)
        self.assertEqual(str(raised.exception), _MESSAGE)
        self.assertEqual(clustering.temporal_clusters, {})


if __name__ == "__main__":
    unittest.main()
