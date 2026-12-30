"""Contrato: update_belief recusa confidence inválido antes de registrar ou gravar.

Sonda na base ``3498dad6376d292270bbddfb5eb3453b51a4f86a``, CPython 3.11.18,
produção ainda a da base. ``BeliefTracker.update_belief`` grava a crença e só
depois soma ``confidence`` na média móvel:

- default ``0.7``, ``0``, ``1``, ``0.0``, ``1.0``, ``0.8`` e ``0.9`` atualizam
  a crença e a média a partir de ``0.5``.
- ``True``/``False`` atualizam e gravam o bool; a média vira ``0.75``/``0.25``.
- ``-0.1``, ``1.1`` e ``2.0`` atualizam; ``2.0`` deixa a confiança do estado
  em ``1.25``.
- NaN e ±infinito atualizam e envenenam a confiança do estado.
- ``\"0.7\"``, ``None``, lista e ``Decimal`` levantam ``TypeError`` depois de
  registrar o agente e gravar a crença; ``belief_updates`` permanece vazio e
  a confiança do estado fica ``0.5``.
- ``numpy.float64(0.7)`` e ``numpy.int64(1)`` atualizam; ``numpy.True_`` grava
  o numpy bool.

Hipóteses:
- H1: confidence inválido já era ``ValueError``
  ``confidence deve ser um número finito em [0, 1]`` antes de registrar o
  agente ou gravar a crença. Falsifica se a chamada devolve, se o agente
  aparece, se a crença muda ou se a mensagem é outra.
- H2: bool já era recusado, apesar de ser subclasse de ``int``. Falsifica
  se ``True`` ou ``False`` atualizam.
- H3: NaN, ±infinito, fora de [0, 1], ``str``, ``None`` e recipientes já
  eram recusados antes de qualquer escrita. Falsifica se a crença aparece
  ou se o ``TypeError`` da soma ocorre depois do registro.
- H4: default, ``0``, ``1``, ``0.0``, ``1.0``, ``0.8`` e ``0.9`` preservam
  o caminho medido, inclusive a média móvel a partir de ``0.5`` e o
  auto-registro. Falsifica se passam a levantar ou se a média muda.
"""
from __future__ import annotations

import math
import unittest
from decimal import Decimal

import numpy as np
from hypothesis import given, settings, strategies as st

from core.cognitivo.belief_tracker import BeliefTracker
from core.constitutional_brain import BeliefTracker as FacadeBeliefTracker

_MESSAGE = "confidence deve ser um número finito em [0, 1]"
_BAD = (
    True,
    False,
    -0.1,
    1.1,
    2.0,
    float("nan"),
    float("inf"),
    float("-inf"),
    "0.7",
    None,
    [0.7],
    b"0.7",
    Decimal("0.7"),
    np.int64(1),
    np.True_,
    np.float64("nan"),
)


def _moving_average(confidence):
    return (0.5 + confidence) / 2


class BeliefTrackerConfidenceContractTests(unittest.TestCase):
    def test_facade_reexports_the_same_tracker_class(self):
        self.assertIs(FacadeBeliefTracker, BeliefTracker)

    def test_valid_confidence_updates_belief_and_moving_average(self):
        expected = (0, 1, 0.0, 1.0, 0.7, 0.8, 0.9)
        for confidence in expected:
            with self.subTest(confidence=confidence):
                tracker = BeliefTracker()
                tracker.update_belief("agent", "k", True, "observed", confidence)
                state = tracker.mental_states["agent"]
                self.assertEqual(state.beliefs, {"k": True})
                self.assertAlmostEqual(state.confidence, _moving_average(confidence))
                self.assertEqual(len(tracker.belief_updates), 1)
                self.assertEqual(tracker.belief_updates[0].confidence, confidence)

        tracker = BeliefTracker()
        tracker.register_agent("agent")
        tracker.update_belief("agent", "k", True, "observed")
        self.assertEqual(tracker.mental_states["agent"].beliefs, {"k": True})
        self.assertAlmostEqual(tracker.mental_states["agent"].confidence, 0.6)
        self.assertEqual(tracker.belief_updates[0].confidence, 0.7)

    def test_invalid_confidence_is_rejected_before_register_or_write(self):
        for confidence in _BAD:
            with self.subTest(confidence=repr(confidence)):
                tracker = BeliefTracker()
                with self.assertRaises(ValueError) as raised:
                    tracker.update_belief("ghost", "k", True, "observed", confidence)
                self.assertEqual(str(raised.exception), _MESSAGE)
                self.assertEqual(tracker.mental_states, {})
                self.assertEqual(tracker.belief_updates, [])

                tracker.register_agent("agent")
                with self.assertRaises(ValueError) as raised:
                    tracker.update_belief("agent", "k", True, "observed", confidence)
                self.assertEqual(str(raised.exception), _MESSAGE)
                state = tracker.mental_states["agent"]
                self.assertEqual(state.beliefs, {})
                self.assertEqual(state.confidence, 0.5)
                self.assertEqual(tracker.belief_updates, [])

    def test_int_subclass_zero_and_one_still_update(self):
        class Level(int):
            pass

        for confidence in (Level(0), Level(1)):
            with self.subTest(confidence=confidence):
                tracker = BeliefTracker()
                tracker.update_belief("agent", "k", True, "observed", confidence)
                self.assertEqual(tracker.belief_updates[0].confidence, confidence)
                self.assertAlmostEqual(
                    tracker.mental_states["agent"].confidence,
                    _moving_average(confidence),
                )

    def test_numpy_float64_in_unit_interval_still_updates(self):
        tracker = BeliefTracker()
        confidence = np.float64(0.7)
        tracker.update_belief("agent", "k", True, "observed", confidence)
        self.assertEqual(tracker.belief_updates[0].confidence, confidence)
        self.assertAlmostEqual(tracker.mental_states["agent"].confidence, 0.6)

    @settings(max_examples=20, deadline=None)
    @given(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
    def test_generated_unit_interval_confidence_is_kept(self, confidence):
        tracker = BeliefTracker()
        tracker.update_belief("agent", "k", True, "observed", confidence)
        stored = tracker.belief_updates[0].confidence
        self.assertEqual(stored, confidence)
        self.assertTrue(math.isfinite(stored))
        self.assertAlmostEqual(
            tracker.mental_states["agent"].confidence,
            _moving_average(confidence),
        )

    @settings(max_examples=20, deadline=None)
    @given(
        st.one_of(
            st.floats(max_value=-1e-12, allow_nan=False, allow_infinity=False),
            st.floats(min_value=1.0 + 1e-12, allow_nan=False, allow_infinity=False),
        )
    )
    def test_generated_out_of_range_confidence_is_rejected(self, confidence):
        tracker = BeliefTracker()
        with self.assertRaises(ValueError) as raised:
            tracker.update_belief("ghost", "k", True, "observed", confidence)
        self.assertEqual(str(raised.exception), _MESSAGE)
        self.assertEqual(tracker.mental_states, {})
        self.assertEqual(tracker.belief_updates, [])


if __name__ == "__main__":
    unittest.main()
