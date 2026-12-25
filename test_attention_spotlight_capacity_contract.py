"""Contrato: AttentionalSpotlight recusa capacity inválido na construção.

Sonda na base ``60cbe6877f7464d2202473260cce271fed749eae``, CPython 3.11.18,
produção ainda a da base. ``AttentionalSpotlight.__init__`` grava ``capacity``
sem guarda:

- default ``3``, ``1`` e ``2`` constroem; ``focus_on`` preenche até a
  capacidade e, no estouro, remove o item de menor saliência.
- ``0``, ``-1`` e ``False`` constroem; o primeiro ``focus_on`` levanta
  ``ValueError: min() arg is an empty sequence``.
- ``True`` e ``1.5`` constroem; o spotlight trata o valor como teto.
- ``\"3\"`` e ``None`` constroem; ``focus_on`` levanta ``TypeError`` de
  comparação.

Hipóteses:
- H1: capacity inválido já era ``ValueError``
  ``capacity deve ser inteiro >= 1`` no ``__init__``. Falsifica se o
  construtor devolve instância ou se a mensagem é outra.
- H2: bool já era recusado, apesar de ser subclasse de ``int``. Falsifica
  se ``True`` ou ``False`` constroem.
- H3: ``0`` e negativo já eram recusados. Falsifica se constroem.
- H4: default ``3`` e ``capacity>=1`` preservam o caminho medido, inclusive
  a remoção do menos saliente e o pickle da instância válida. Falsifica se
  passam a levantar, se o teto deixa de valer ou se o unpickle perde o
  estado.
"""
from __future__ import annotations

import pickle
import unittest

from hypothesis import given, settings, strategies as st

from core.cognitivo.attention import AttentionalSpotlight, StimulusItem

_MESSAGE = "capacity deve ser inteiro >= 1"
_BAD = (
    0,
    -1,
    True,
    False,
    1.5,
    "3",
    None,
)


def mk(salience, stimulus_id):
    return StimulusItem(
        stimulus_id=stimulus_id,
        stimulus_type="visual",
        content=stimulus_id,
        salience=salience,
        priority=0.0,
        timestamp=0.0,
    )


def ids(items):
    return [item.stimulus_id for item in items]


class AttentionalSpotlightCapacityContractTests(unittest.TestCase):
    def test_default_capacity_is_three(self):
        spot = AttentionalSpotlight()
        self.assertEqual(spot.capacity, 3)
        self.assertIs(type(spot.capacity), int)
        for index, salience in enumerate((0.9, 0.2, 0.8, 0.5)):
            spot.focus_on(mk(salience, f"id{index}"))
        self.assertEqual(ids(spot.spotlight), ["id0", "id2", "id3"])
        self.assertEqual(len(spot.spotlight), 3)

    def test_capacity_one_keeps_single_item(self):
        spot = AttentionalSpotlight(capacity=1)
        self.assertEqual(spot.capacity, 1)
        spot.focus_on(mk(0.5, "weak"))
        spot.focus_on(mk(0.9, "strong"))
        self.assertEqual(ids(spot.spotlight), ["strong"])

    def test_capacity_two_evicts_least_salient(self):
        spot = AttentionalSpotlight(capacity=2)
        self.assertEqual(spot.capacity, 2)
        spot.focus_on(mk(0.9, "high"))
        spot.focus_on(mk(0.2, "low"))
        spot.focus_on(mk(0.8, "mid"))
        self.assertEqual(ids(spot.spotlight), ["high", "mid"])
        self.assertEqual(len(spot.spotlight), 2)

    def test_capacity_three_evicts_least_salient_on_overflow(self):
        spot = AttentionalSpotlight(capacity=3)
        for index, salience in ((0, 0.9), (1, 0.2), (2, 0.8)):
            spot.focus_on(mk(salience, f"id{index}"))
        spot.focus_on(mk(0.5, "id3"))
        self.assertEqual(ids(spot.spotlight), ["id0", "id2", "id3"])

    def test_invalid_capacity_is_rejected_at_construction(self):
        for bad in _BAD:
            with self.subTest(capacity=repr(bad)):
                with self.assertRaises(ValueError) as raised:
                    AttentionalSpotlight(capacity=bad)
                self.assertEqual(str(raised.exception), _MESSAGE)

    def test_valid_instance_survives_pickle_roundtrip(self):
        spot = AttentionalSpotlight(capacity=2)
        spot.focus_on(mk(0.4, "keep"))
        restored = pickle.loads(pickle.dumps(spot))
        self.assertEqual(restored.capacity, 2)
        self.assertEqual(ids(restored.spotlight), ["keep"])
        restored.focus_on(mk(0.1, "low"))
        restored.focus_on(mk(0.9, "high"))
        self.assertEqual(ids(restored.spotlight), ["keep", "high"])

    @settings(max_examples=20, deadline=None)
    @given(st.integers(min_value=1, max_value=8))
    def test_generated_positive_int_capacity_constructs(self, capacity):
        spot = AttentionalSpotlight(capacity=capacity)
        self.assertEqual(spot.capacity, capacity)
        for index in range(capacity + 1):
            spot.focus_on(mk(0.4 + (index * 0.05), f"c{index}"))
        self.assertEqual(len(spot.spotlight), capacity)
        self.assertNotIn("c0", ids(spot.spotlight))

    @settings(max_examples=20, deadline=None)
    @given(st.integers(max_value=0))
    def test_generated_non_positive_int_capacity_is_rejected(self, capacity):
        with self.assertRaises(ValueError) as raised:
            AttentionalSpotlight(capacity=capacity)
        self.assertEqual(str(raised.exception), _MESSAGE)


if __name__ == "__main__":
    unittest.main()
