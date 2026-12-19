"""Contrato: orçamento reserva consumo dentro do limite e não muda ao negar uma operação."""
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
    True, False, None, -1, _Int(-2), 1.0, 1.5, 0.0, -0.0, -1.5,
    float("nan"), float("inf"), float("-inf"), _Float(2.5), _Float(float("nan")),
    "1", "", b"1", bytearray(b"1"), [1], (1,), {1: 1}, Decimal("1.5"),
    Decimal("-1"), Fraction(1, 2), Fraction(-1, 2), np.float64(1.25),
    np.float64("nan"), np.float32(1.25), np.int64(2), np.int64(-3), np.True_, np.False_,
)

_BAD_CONSUME = (
    True, False, None, -1, _Int(-2), -1.5, float("nan"), float("inf"), float("-inf"),
    _Float(-0.5), _Float(float("nan")), _Float(float("inf")), "1", "", b"1",
    bytearray(b"1"), [1], (1,), {1: 1}, Decimal("1.5"), Decimal("-1"),
    Fraction(1, 2), Fraction(-1, 2), np.float64("nan"), np.float64("inf"),
    np.float32(1.25), np.int64(2), np.int64(-3), np.True_, np.False_,
)

_REQUEST_MESSAGE = "amount must be a non-negative int"
_CONSUME_MESSAGE = "amount must be a finite non-negative number"


def _fresh():
    budget = RealCognitiveBudgetEnforcer()
    return budget, ResourceType.REASONING_CYCLES


class CognitiveBudgetAmountBoundaryTests(unittest.TestCase):
    def test_request_is_pure_and_reserve_and_consume_never_exceed_limit(self):
        budget, resource = _fresh()
        limit = budget.limits[resource]
        self.assertTrue(budget.request_budget(resource, 0))
        self.assertEqual(budget.usage[resource], 0)
        self.assertTrue(budget.request_budget(resource, limit))
        self.assertEqual(budget.usage[resource], 0)
        self.assertTrue(budget.reserve_budget(resource, 1))
        self.assertTrue(budget.reserve_budget(resource, _Int(3)))
        self.assertEqual(budget.usage[resource], 4)
        self.assertTrue(budget.reserve_budget(resource, limit - 4))
        self.assertEqual(budget.usage[resource], limit)
        before = dict(budget.usage)
        self.assertFalse(budget.request_budget(resource, 1))
        self.assertFalse(budget.reserve_budget(resource, 1))
        self.assertFalse(budget.request_budget(resource, 10**20))
        self.assertEqual(budget.usage, before)

        budget, resource = _fresh()
        limit = budget.limits[resource]
        for amount, expected_usage in (
            (0, 0), (1, 1), (1.5, 1.5), (0.0, 0.0), (-0.0, 0.0),
            (_Int(3), 3), (_Float(2.5), 2.5), (np.float64(1.25), np.float64(1.25)),
        ):
            with self.subTest(amount=repr(amount)):
                probe, probe_resource = _fresh()
                self.assertTrue(probe.consume(probe_resource, amount))
                self.assertEqual(probe.usage[probe_resource], expected_usage)

        self.assertTrue(budget.consume(resource, limit - 1.5))
        before = dict(budget.usage)
        self.assertFalse(budget.consume(resource, 2))
        self.assertFalse(budget.consume(resource, 10**20))
        self.assertEqual(budget.usage, before)
        with self.assertRaises(KeyError):
            budget.request_budget("missing", 1)
        with self.assertRaises(KeyError):
            budget.consume("missing", 1.5)
        self.assertEqual(budget.usage[resource], limit - 1.5)

    def test_invalid_request_amount_does_not_change_usage(self):
        for amount in _BAD_REQUEST:
            with self.subTest(amount=repr(amount)):
                budget, resource = _fresh()
                before = dict(budget.usage)
                for check in (budget.request_budget, budget.reserve_budget):
                    with self.assertRaisesRegex(TypeError, _REQUEST_MESSAGE):
                        check(resource, amount)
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
        with self.assertRaisesRegex(TypeError, _REQUEST_MESSAGE):
            budget.reserve_budget("missing", True)
        with self.assertRaisesRegex(TypeError, _CONSUME_MESSAGE):
            budget.consume("missing", float("nan"))
        self.assertEqual(set(budget.usage), set(budget.limits))
        self.assertTrue(all(value == 0 for value in budget.usage.values()))

    @settings(max_examples=25, deadline=None)
    @given(st.integers(min_value=0, max_value=10**6))
    def test_generated_requests_reserve_exactly_when_within_limit(self, amount):
        budget, resource = _fresh()
        budget.usage[resource] = 40
        expected = 40 + amount <= budget.limits[resource]
        self.assertIs(budget.request_budget(resource, amount), expected)
        self.assertEqual(budget.usage[resource], 40)
        self.assertIs(budget.reserve_budget(resource, amount), expected)
        self.assertEqual(budget.usage[resource], 40 + amount if expected else 40)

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
    def test_generated_consume_is_bounded_and_finite(self, amount):
        budget, resource = _fresh()
        expected = amount <= budget.limits[resource]
        self.assertIs(budget.consume(resource, amount), expected)
        self.assertEqual(budget.usage[resource], amount if expected else 0)
        self.assertTrue(math.isfinite(budget.usage[resource]))
        self.assertGreaterEqual(budget.usage[resource], 0)


if __name__ == "__main__":
    unittest.main()
