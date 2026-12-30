"""Contrato: store recusa importance inválido antes de gravar no SQLite.

Sonda na base ``1fb7f8f764861e16efd8d582e8af651f7842770c``, CPython 3.11.18,
produção ainda a da base. ``RealHierarchicalMemory.store`` insere
``importance`` sem guarda:

- default ``0.5``, ``0``, ``1``, ``0.0``, ``1.0``, ``0.2`` e ``0.9`` gravam
  e o retrieve devolve o valor.
- ``True``/``False`` gravam ``1.0``/``0.0``.
- ``-0.1``, ``1.1`` e ``2.0`` gravam o valor fora do intervalo.
- NaN e ``None`` gravam NULL; a query vazia devolve ``importance is None``;
  a query por palavra levanta ``TypeError`` de ``-None``.
- ``±inf`` grava e o retrieve devolve o infinito.
- ``\"0.5\"`` é coagido pelo SQLite para ``0.5``.
- ``numpy.int64(1)`` e ``numpy.True_`` gravam BLOB.

Hipóteses:
- H1: importance inválido já era ``ValueError``
  ``importance deve ser um número finito em [0, 1]`` antes do INSERT.
  Falsifica se a chamada devolve id, se a tabela ganha linha, ou se a
  mensagem é outra.
- H2: bool já era recusado, apesar de ser subclasse de ``int``. Falsifica
  se ``True`` ou ``False`` gravam.
- H3: NaN, ``None``, ±infinito, fora de [0, 1] e ``str`` já eram recusados
  antes do INSERT. Falsifica se a linha aparece.
- H4: default, ``0``, ``1``, ``0.0``, ``1.0``, ``0.2`` e ``0.9`` preservam
  o caminho medido, inclusive a ordem por importance e o retrieve.
  Falsifica se passam a levantar ou se o valor gravado muda.
"""
from __future__ import annotations

import math
import unittest
from decimal import Decimal

import numpy as np
from hypothesis import given, settings, strategies as st

from core.constitutional_brain import RealHierarchicalMemory as FacadeMemory
from core.hierarchical_memory import RealHierarchicalMemory

_MESSAGE = "importance deve ser um número finito em [0, 1]"
_BAD = (
    True,
    False,
    -0.1,
    1.1,
    2.0,
    float("nan"),
    float("inf"),
    float("-inf"),
    "0.5",
    None,
    [0.5],
    b"0.5",
    Decimal("0.5"),
    np.int64(1),
    np.True_,
    np.float64("nan"),
)


def _memory():
    memory = RealHierarchicalMemory(":memory:")
    return memory


def _count(memory):
    return memory.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]


class HierarchicalMemoryImportanceContractTests(unittest.TestCase):
    def test_facade_reexports_the_same_memory_class(self):
        self.assertIs(FacadeMemory, RealHierarchicalMemory)

    def test_valid_importance_is_stored_and_retrieved(self):
        expected = (
            (0, 0.0),
            (1, 1.0),
            (0.0, 0.0),
            (1.0, 1.0),
            (0.2, 0.2),
            (0.9, 0.9),
        )
        for importance, stored in expected:
            with self.subTest(importance=importance):
                memory = _memory()
                self.addCleanup(memory.close)
                memory_id = memory.store("alpha", importance=importance)
                row = memory.conn.execute(
                    "SELECT importance, typeof(importance) FROM memories WHERE id=?",
                    (memory_id,),
                ).fetchone()
                self.assertEqual(row, (stored, "real"))
                retrieved = memory.retrieve("alpha", limit=5)
                self.assertEqual(len(retrieved), 1)
                self.assertEqual(retrieved[0]["importance"], stored)
                self.assertEqual(retrieved[0]["content"], "alpha")

        memory = _memory()
        self.addCleanup(memory.close)
        memory_id = memory.store("alpha")
        row = memory.conn.execute(
            "SELECT importance FROM memories WHERE id=?",
            (memory_id,),
        ).fetchone()
        self.assertEqual(row, (0.5,))

    def test_higher_importance_ranks_first_on_keyword_retrieve(self):
        memory = _memory()
        self.addCleanup(memory.close)
        memory.store("low beta", importance=0.2)
        memory.store("high alpha", importance=0.9)
        results = memory.retrieve("alpha beta", limit=1)
        self.assertEqual([item["content"] for item in results], ["high alpha"])

    def test_invalid_importance_is_rejected_before_insert(self):
        for importance in _BAD:
            with self.subTest(importance=repr(importance)):
                memory = _memory()
                self.addCleanup(memory.close)
                with self.assertRaises(ValueError) as raised:
                    memory.store("alpha", importance=importance)
                self.assertEqual(str(raised.exception), _MESSAGE)
                self.assertEqual(_count(memory), 0)
                self.assertEqual(
                    memory.conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0],
                    0,
                )

    def test_int_subclass_zero_and_one_still_store(self):
        class Level(int):
            pass

        for importance, stored in ((Level(0), 0.0), (Level(1), 1.0)):
            with self.subTest(importance=importance):
                memory = _memory()
                self.addCleanup(memory.close)
                memory_id = memory.store("alpha", importance=importance)
                row = memory.conn.execute(
                    "SELECT importance FROM memories WHERE id=?",
                    (memory_id,),
                ).fetchone()
                self.assertEqual(row, (stored,))

    def test_numpy_float64_in_unit_interval_still_stores(self):
        memory = _memory()
        self.addCleanup(memory.close)
        memory_id = memory.store("alpha", importance=np.float64(0.5))
        row = memory.conn.execute(
            "SELECT importance FROM memories WHERE id=?",
            (memory_id,),
        ).fetchone()
        self.assertEqual(row, (0.5,))

    @settings(max_examples=20, deadline=None)
    @given(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
    def test_generated_unit_interval_importance_is_kept(self, importance):
        memory = _memory()
        self.addCleanup(memory.close)
        memory_id = memory.store("alpha", importance=importance)
        row = memory.conn.execute(
            "SELECT importance FROM memories WHERE id=?",
            (memory_id,),
        ).fetchone()
        self.assertEqual(row[0], importance)
        self.assertTrue(math.isfinite(row[0]))

    @settings(max_examples=20, deadline=None)
    @given(
        st.one_of(
            st.floats(max_value=-1e-12, allow_nan=False, allow_infinity=False),
            st.floats(min_value=1.0 + 1e-12, allow_nan=False, allow_infinity=False),
        )
    )
    def test_generated_out_of_range_importance_is_rejected(self, importance):
        memory = _memory()
        self.addCleanup(memory.close)
        with self.assertRaises(ValueError) as raised:
            memory.store("alpha", importance=importance)
        self.assertEqual(str(raised.exception), _MESSAGE)
        self.assertEqual(_count(memory), 0)


if __name__ == "__main__":
    unittest.main()
