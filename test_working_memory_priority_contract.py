"""Contrato: prioritize_item recusa priority inválido antes de alterar activation.

Sonda na base ``40db6ce13789a7ccabbeea0bd503efa9500da3e1``, CPython 3.11.18,
produção ainda a da base. ``CentralExecutive.prioritize_item`` multiplica
``priority * 0.3`` e grava ``min(1.0, activation + boost)`` sem guarda.

- ``1.0`` depois ``10.0`` produzem ``0.8`` e ``1.0``.
- ``True``/``False``, NaN, ±infinito, ``\"1.0\"``, ``None``, lista,
  ``Decimal``, ``numpy.int64`` e ``numpy.True_`` alteram activation ou
  levantam ``TypeError``.
- ``numpy.float64(1.0)`` e subclasse de ``int`` ``1`` produzem ``0.8``.
- ``allocate_attention(..., strength=2.0)`` continua devolvendo ``1.0``.

Hipóteses:
- H1: priority inválido já era ``ValueError`` antes de gravar. Falsifica
  se a chamada devolve ou se activation muda.
- H2: bool já era recusado, apesar de ser subclasse de ``int``. Falsifica
  se ``True`` ou ``False`` alteram activation.
- H3: NaN, ±infinito, ``str``, ``None``, recipientes, ``Decimal``,
  ``numpy.int64`` e ``numpy.True_`` já eram recusados. Falsifica se
  qualquer um desses altera activation ou levanta só ``TypeError``.
- H4: ``1.0``, ``10.0``, ``0``, ``1``, ``0.5``, ``-0.1``, ``1.1``,
  subclasse de ``int`` ``1`` e ``numpy.float64(1.0)`` preservam o boost
  medido. Falsifica se passam a levantar ou se ``1.0``/``10.0`` deixam
  de produzir ``0.8``/``1.0``.
"""
from __future__ import annotations

import math
import re
import unittest
from decimal import Decimal

import numpy as np
from hypothesis import given, settings, strategies as st

from core.cognitivo.working_memory import CentralExecutive, WorkingMemoryItem
from core.constitutional_brain import CentralExecutive as FacadeExecutive

_FINITE = "priority deve ser um número finito"
_FINITE_RE = re.escape(_FINITE)
_BAD_FINITE = (
    True,
    False,
    float("nan"),
    float("inf"),
    float("-inf"),
    "1.0",
    None,
    [1.0],
    Decimal("1.0"),
    np.int64(1),
    np.True_,
    np.float64("nan"),
)


class _Int(int):
    pass


def _item(activation=0.5):
    return WorkingMemoryItem("i", "c", "verbal", activation, 0.0, 0.0)


def _expected(priority, activation=0.5):
    return min(1.0, activation + priority * 0.3)


class WorkingMemoryPriorityContractTests(unittest.TestCase):
    def test_facade_reexports_the_same_executive_class(self):
        self.assertIs(FacadeExecutive, CentralExecutive)

    def test_characterized_priorities_keep_measured_activation(self):
        item = _item()
        executive = CentralExecutive()
        self.assertIsNone(executive.prioritize_item(item, 1.0))
        self.assertEqual(item.activation, 0.8)
        self.assertIsNone(executive.prioritize_item(item, 10.0))
        self.assertEqual(item.activation, 1.0)

    def test_finite_priorities_keep_measured_boost(self):
        cases = (
            (0, 0.5),
            (1, 0.8),
            (0.5, 0.65),
            (-0.1, 0.47),
            (1.1, 0.83),
        )
        for priority, expected in cases:
            with self.subTest(priority=priority):
                item = _item()
                CentralExecutive().prioritize_item(item, priority)
                self.assertAlmostEqual(item.activation, expected)

    def test_int_subclass_and_numpy_float64_still_boost(self):
        item = _item()
        CentralExecutive().prioritize_item(item, _Int(1))
        self.assertEqual(item.activation, 0.8)
        item = _item()
        CentralExecutive().prioritize_item(item, np.float64(1.0))
        self.assertEqual(float(item.activation), 0.8)

    @settings(max_examples=25, deadline=None)
    @given(st.floats(allow_nan=False, allow_infinity=False))
    def test_generated_finite_priority_keeps_formula(self, priority):
        item = _item()
        CentralExecutive().prioritize_item(item, priority)
        expected = _expected(priority)
        if math.isfinite(expected):
            self.assertAlmostEqual(float(item.activation), expected)
        else:
            self.assertFalse(math.isfinite(item.activation))

    def test_invalid_priority_is_rejected_before_activation_write(self):
        for bad in _BAD_FINITE:
            with self.subTest(priority=repr(bad)):
                item = _item()
                with self.assertRaisesRegex(ValueError, _FINITE_RE):
                    CentralExecutive().prioritize_item(item, bad)
                self.assertEqual(item.activation, 0.5)

    def test_invalid_priority_after_valid_boost_preserves_activation(self):
        item = _item()
        CentralExecutive().prioritize_item(item, 1.0)
        self.assertEqual(item.activation, 0.8)
        with self.assertRaisesRegex(ValueError, _FINITE_RE):
            CentralExecutive().prioritize_item(item, True)
        self.assertEqual(item.activation, 0.8)

    def test_allocate_attention_clamp_control_is_unchanged(self):
        allocation = CentralExecutive().allocate_attention("planning", strength=2.0)
        self.assertEqual(allocation["strength"], 1.0)


if __name__ == "__main__":
    unittest.main()
