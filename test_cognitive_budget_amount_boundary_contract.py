"""Contrato: request_budget e consume recusam amount inválido antes de usar o mapa.

Sonda na base a6d7a82, CPython 3.11.18, RealCognitiveBudgetEnforcer novo
por chamada, recurso REASONING_CYCLES, uso inicial 0:

- request_budget(True/False) devolve True e não consome. 1.0, -1, -1.5,
  Decimal, Fraction, np.int64 e np.float64 também devolvem bool.
  NaN e +infinito devolvem False. -infinito devolve True.
  None, str, bytes, lista, tupla e dict levantam TypeError de operando.
- consume(True) grava 1. consume(False) grava 0. Negativo reduz o uso.
  NaN, ±infinito, Decimal, Fraction, np.float32 e np.int64 gravam.
  None e recipientes levantam TypeError de operando, sem gravar.
- 0, 1, 10**20, subclasse de int e, no consume, float finito, -0.0,
  subclasse de float e np.float64 finito seguem o caminho já medido.
  10**20 no request devolve False e não consome. Chave ausente com
  amount válido é KeyError.

Hipóteses:
- H1: bool, negativo, NaN e infinito em request_budget já eram TypeError
  "amount must be a non-negative int" e não mudavam o uso. Falsifica se
  a chamada devolve bool ou se a mensagem é a do operando.
- H2: float, Decimal, Fraction e numpy que não são int já eram esse
  TypeError no request. Falsifica se a chamada devolve bool.
- H3: bool, negativo, NaN, infinito e não-int/float no consume já eram
  TypeError "amount must be a finite non-negative number" e não mudavam
  o uso. Falsifica se o uso muda ou se a mensagem é a do operando.
- H4: int não negativo, subclasse de int, 10**20 e, no consume, float
  finito não negativo, -0.0, subclasse de float e np.float64 finito
  preservam o caminho medido. Falsifica se um desses passa a levantar.
- H5: amount inválido com chave ausente já era TypeError do amount, não
  KeyError. Falsifica se a chave é consultada antes do amount.
"""
import math
import unittest
from decimal import Decimal
from fractions import Fraction

import numpy as np
from hypothesis import given, settings, strategies as st

from core.cognitive_budget import RealCognitiveBudgetEnforcer, ResourceType


class _Int(int):
    pass


class _Float(float):
    pass


_BAD_REQUEST = (
    True,
    False,
    None,
    -1,
    _Int(-2),
    1.0,
    1.5,
    0.0,
    -0.0,
    -1.5,
    float("nan"),
    float("inf"),
    float("-inf"),
    _Float(2.5),
    _Float(float("nan")),
    "1",
    "",
    b"1",
    bytearray(b"1"),
    [1],
    (1,),
    {1: 1},
    Decimal("1.5"),
    Decimal("-1"),
    Fraction(1, 2),
    Fraction(-1, 2),
    np.float64(1.25),
    np.float64("nan"),
    np.float32(1.25),
    np.int64(2),
    np.int64(-3),
    np.True_,
    np.False_,
)

_BAD_CONSUME = (
    True,
    False,
    None,
    -1,
    _Int(-2),
    -1.5,
    float("nan"),
    float("inf"),
    float("-inf"),
    _Float(-0.5),
    _Float(float("nan")),
    _Float(float("inf")),
    "1",
    "",
    b"1",
    bytearray(b"1"),
    [1],
    (1,),
    {1: 1},
    Decimal("1.5"),
    Decimal("-1"),
    Fraction(1, 2),
    Fraction(-1, 2),
    np.float64("nan"),
    np.float64("inf"),
    np.float32(1.25),
    np.int64(2),
    np.int64(-3),
    np.True_,
    np.False_,
)

_REQUEST_MESSAGE = "amount must be a non-negative int"
_CONSUME_MESSAGE = "amount must be a finite non-negative number"


def _fresh():
    budget = RealCognitiveBudgetEnforcer()
    return budget, ResourceType.REASONING_CYCLES


class CognitiveBudgetAmountBoundaryTests(unittest.TestCase):
    def test_measured_valid_amounts_keep_the_recorded_path(self):
        budget, resource = _fresh()
        limit = budget.limits[resource]
        self.assertTrue(budget.request_budget(resource, 0))
        self.assertTrue(budget.request_budget(resource, 1))
        self.assertTrue(budget.request_budget(resource, _Int(3)))
        self.assertFalse(budget.request_budget(resource, 10**20))
        self.assertEqual(budget.usage[resource], 0)

        budget.usage[resource] = limit - 1
        before = dict(budget.usage)
        self.assertTrue(budget.request_budget(resource, 1))
        self.assertFalse(budget.request_budget(resource, 2))
        self.assertEqual(budget.usage, before)

        budget, resource = _fresh()
        for amount, expected in (
            (0, 0),
            (1, 1),
            (1.5, 1.5),
            (0.0, 0.0),
            (-0.0, 0.0),
            (10**20, 10**20),
            (_Int(3), 3),
            (_Float(2.5), 2.5),
            (np.float64(1.25), np.float64(1.25)),
        ):
            with self.subTest(amount=repr(amount)):
                probe, probe_resource = _fresh()
                probe.consume(probe_resource, amount)
                self.assertEqual(probe.usage[probe_resource], expected)

        budget.consume(resource, 1.5)
        budget.consume(resource, limit)
        self.assertEqual(budget.usage[resource], limit + 1.5)
        with self.assertRaises(KeyError):
            budget.request_budget("missing", 1)
        with self.assertRaises(KeyError):
            budget.consume("missing", 1.5)
        self.assertEqual(budget.usage[resource], limit + 1.5)

    def test_invalid_request_amount_does_not_change_usage(self):
        for amount in _BAD_REQUEST:
            with self.subTest(amount=repr(amount)):
                budget, resource = _fresh()
                before = dict(budget.usage)
                with self.assertRaisesRegex(TypeError, _REQUEST_MESSAGE):
                    budget.request_budget(resource, amount)
                self.assertEqual(budget.usage, before)

    def test_invalid_consume_amount_does_not_change_usage(self):
        for amount in _BAD_CONSUME:
            with self.subTest(amount=repr(amount)):
                budget, resource = _fresh()
                before = dict(budget.usage)
                with self.assertRaisesRegex(TypeError, _CONSUME_MESSAGE):
                    budget.consume(resource, amount)
                self.assertEqual(budget.usage, before)

    def test_invalid_amount_is_reported_before_a_missing_resource(self):
        budget, _resource = _fresh()
        with self.assertRaisesRegex(TypeError, _REQUEST_MESSAGE):
            budget.request_budget("missing", True)
        with self.assertRaisesRegex(TypeError, _CONSUME_MESSAGE):
            budget.consume("missing", float("nan"))
        self.assertEqual(set(budget.usage), set(budget.limits))
        self.assertTrue(all(value == 0 for value in budget.usage.values()))

    @settings(max_examples=25, deadline=None)
    @given(st.integers(min_value=0, max_value=10**6))
    def test_generated_non_negative_int_request_does_not_consume(self, amount):
        budget, resource = _fresh()
        budget.usage[resource] = 40
        expected = 40 + amount <= budget.limits[resource]
        self.assertIs(budget.request_budget(resource, amount), expected)
        self.assertEqual(budget.usage[resource], 40)

    @settings(max_examples=25, deadline=None)
    @given(
        st.one_of(
            st.integers(min_value=0, max_value=10**6),
            st.floats(
                min_value=0.0,
                max_value=1e6,
                allow_nan=False,
                allow_infinity=False,
                allow_subnormal=False,
            ),
        )
    )
    def test_generated_finite_non_negative_consume_adds_the_amount(self, amount):
        budget, resource = _fresh()
        budget.consume(resource, amount)
        self.assertEqual(budget.usage[resource], 0 + amount)
        self.assertTrue(math.isfinite(budget.usage[resource]))
        self.assertGreaterEqual(budget.usage[resource], 0)


if __name__ == "__main__":
    unittest.main()
