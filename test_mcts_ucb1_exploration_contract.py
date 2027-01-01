"""Contrato: MCTSNode.ucb1 recusa exploration_constant inválido antes de calcular.

Sonda na base ``2dd3fc36c05f091353ddc872a982b672288f716e``, CPython 3.11.18,
produção ainda a da base. ``RealMCTSPlanner.__init__`` já recusa constante
bool, não ``Real``, não finita ou negativa. ``MCTSNode.ucb1`` multiplica
``exploration_constant * math.sqrt(...)`` sem guarda. Nó com ``visits == 0``
devolve ``inf`` sem olhar a constante. ``best_child`` só repassa o argumento.

- default e ``1.414`` produzem ``1.5195130088268243``.
- ``True``/``False``, NaN, ±infinito, ``-0.1``, ``\"1.4\"``, ``None``, lista,
  ``Decimal``, ``numpy.True_`` e ``numpy.float64(\"nan\")`` calculam ou
  levantam ``TypeError`` da multiplicação.
- ``numpy.float64(1.414)``, ``numpy.int64(1)`` e subclasses de ``int``/``float``
  calculam o UCB finito correspondente.

Hipóteses:
- H1: constante inválida já era recusada antes de devolver UCB. Falsifica
  se a chamada devolve um número, NaN ou ``inf``.
- H2: bool já era recusado, apesar de ser subclasse de ``int``. Falsifica
  se ``True`` ou ``False`` devolvem UCB.
- H3: NaN, ±infinito, negativo, ``str``, ``None``, recipientes, ``Decimal``,
  ``numpy.True_`` e ``numpy.float64(\"nan\")`` já eram recusados. Falsifica
  se qualquer um desses devolve UCB ou levanta só ``TypeError``.
- H4: default, ``1.414``, ``0``, ``0.0``, ``2``, ``numpy.float64(1.414)``,
  ``numpy.int64(1)`` e subclasses de ``int``/``float`` preservam a fórmula
  medida. Falsifica se passam a levantar ou se os valores da tabela mudam.
- H5: nó com ``visits == 0`` já recusava constante inválida antes de
  devolver ``inf``. Falsifica se ``True`` ou NaN ainda devolvem ``inf``.
"""
from __future__ import annotations

import math
import random
import re
import unittest
from decimal import Decimal

import numpy as np
from hypothesis import given, settings, strategies as st

from core.cognitivo.mcts_planner import MCTSNode, PlanResult, RealMCTSPlanner
from core.constitutional_brain import MCTSNode as FacadeNode

_TYPE = "exploration_constant must be a real number"
_FINITE = "exploration_constant must be finite"
_NEGATIVE = "exploration_constant must be non-negative"
_TYPE_RE = re.escape(_TYPE)
_FINITE_RE = re.escape(_FINITE)
_NEGATIVE_RE = re.escape(_NEGATIVE)
_BAD_TYPE = (
    True,
    False,
    "1.4",
    None,
    [1.4],
    Decimal("1.4"),
    np.True_,
)
_BAD_FINITE = (
    float("nan"),
    float("inf"),
    float("-inf"),
    np.float64("nan"),
)


class _Float(float):
    pass


class _Int(int):
    pass


def _visited():
    parent = MCTSNode(state={}, action_taken=None, parent=None, visits=8)
    child = MCTSNode(
        state={},
        action_taken="a",
        parent=parent,
        visits=4,
        total_reward=2.0,
    )
    return child


def _unvisited():
    parent = MCTSNode(state={}, action_taken=None, parent=None, visits=8)
    return MCTSNode(state={}, action_taken="a", parent=parent, visits=0)


def _two_children():
    parent = MCTSNode(state={}, action_taken=None, parent=None, visits=8)
    first = MCTSNode(
        state={},
        action_taken="a",
        parent=parent,
        visits=4,
        total_reward=2.0,
    )
    second = MCTSNode(
        state={},
        action_taken="b",
        parent=parent,
        visits=4,
        total_reward=1.0,
    )
    parent.children = [first, second]
    return parent


def _formula(constant, visits=4, reward=2.0, parent_visits=8):
    exploitation = reward / visits
    exploration = constant * math.sqrt(
        math.log(max(parent_visits, 1)) / visits
    )
    return exploitation + exploration


class MCTSUcb1ExplorationContractTests(unittest.TestCase):
    def test_facade_reexports_the_same_node_class(self):
        self.assertIs(FacadeNode, MCTSNode)

    def test_characterized_constants_keep_measured_ucb(self):
        node = _visited()
        self.assertEqual(node.ucb1(), 1.5195130088268243)
        self.assertEqual(node.ucb1(1.414), 1.5195130088268243)
        self.assertEqual(node.ucb1(0), 0.5)
        self.assertEqual(node.ucb1(0.0), 0.5)
        self.assertEqual(node.ucb1(2), 1.942026886600883)

    def test_real_subclasses_and_numpy_keep_measured_ucb(self):
        node = _visited()
        self.assertEqual(node.ucb1(_Float(1.414)), node.ucb1(1.414))
        self.assertEqual(node.ucb1(_Int(1)), node.ucb1(1))
        self.assertEqual(node.ucb1(np.float64(1.414)), node.ucb1(1.414))
        self.assertEqual(node.ucb1(np.int64(1)), node.ucb1(1))
        self.assertTrue(math.isfinite(node.ucb1(np.float64(1.414))))
        self.assertTrue(math.isfinite(node.ucb1(np.int64(1))))

    def test_unvisited_node_with_default_constant_still_returns_inf(self):
        self.assertEqual(_unvisited().ucb1(), float("inf"))

    @settings(max_examples=25, deadline=None)
    @given(st.floats(min_value=0.0, allow_nan=False, allow_infinity=False))
    def test_generated_non_negative_finite_constant_keeps_formula(self, constant):
        node = _visited()
        got = node.ucb1(constant)
        expected = _formula(constant)
        if math.isfinite(expected):
            self.assertAlmostEqual(got, expected)
        else:
            self.assertFalse(math.isfinite(got))

    def test_best_child_still_selects_higher_reward(self):
        self.assertEqual(_two_children().best_child().action_taken, "a")

    def test_plan_with_valid_iterations_still_runs(self):
        random.seed(1)
        result = RealMCTSPlanner(max_depth=1).plan(
            "secure the system",
            max_iterations=3,
        )
        self.assertIsInstance(result, PlanResult)
        self.assertEqual(result.iterations_run, 3)

    def test_invalid_type_or_bool_is_rejected(self):
        for bad in _BAD_TYPE:
            with self.subTest(constant=repr(bad)):
                with self.assertRaisesRegex(TypeError, _TYPE_RE):
                    _visited().ucb1(bad)

    def test_non_finite_constant_is_rejected(self):
        for bad in _BAD_FINITE:
            with self.subTest(constant=repr(bad)):
                with self.assertRaisesRegex(ValueError, _FINITE_RE):
                    _visited().ucb1(bad)

    def test_negative_constant_is_rejected(self):
        with self.assertRaisesRegex(ValueError, _NEGATIVE_RE):
            _visited().ucb1(-0.1)

    def test_unvisited_node_rejects_invalid_constant_before_inf(self):
        with self.assertRaisesRegex(TypeError, _TYPE_RE):
            _unvisited().ucb1(True)
        with self.assertRaisesRegex(ValueError, _FINITE_RE):
            _unvisited().ucb1(float("nan"))

    def test_best_child_rejects_invalid_constant(self):
        parent = _two_children()
        with self.assertRaisesRegex(TypeError, _TYPE_RE):
            parent.best_child(True)
        with self.assertRaisesRegex(ValueError, _FINITE_RE):
            parent.best_child(float("nan"))

    def test_constructor_still_rejects_boolean_constant(self):
        with self.assertRaisesRegex(TypeError, _TYPE_RE):
            RealMCTSPlanner(exploration_constant=True)


if __name__ == "__main__":
    unittest.main()
