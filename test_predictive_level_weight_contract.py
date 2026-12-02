"""Contrato: nível, contexto e peso inválidos não entram na codificação preditiva.

Critérios, escritos antes da correção, na base a33d1402a011928f96c543a0076a167466f15efb:

- nível que não é int exato (bool, float 1.0, NaN, texto) levanta TypeError e
  não aumenta o balde hierárquico correspondente;
- nível int fora dos baldes existentes levanta ValueError, também sem gravar;
- contexto que não é dict exato levanta TypeError antes de incrementar
  total_predictions;
- níveis 0–4 com dict exato preservam o texto e a confiança já medidos;
- attention_weight bool ou não-real levanta TypeError; NaN, ±inf e fora de
  [0, 1] levantam ValueError; 0, 1 e fração em [0, 1] multiplicam a magnitude.
"""
import contextlib
import io
import math
import unittest
from fractions import Fraction

from hypothesis import given, settings, strategies as st

from core.cognitivo.predictive_coding import PredictionError, RealPredictiveCodingSystem


def _system():
    with contextlib.redirect_stdout(io.StringIO()):
        return RealPredictiveCodingSystem()


def _counts(system):
    return (
        system.total_predictions,
        {level: len(bucket) for level, bucket in system.predictions.items()},
    )


def _error(magnitude=1.0):
    return PredictionError("e", 0, "predicted", "observed", magnitude, magnitude)


class _Level(int):
    """Subclasse de int: não é o inteiro exato do balde."""


class _Context(dict):
    """Subclasse de dict: não é o recipiente exato."""


class PredictiveLevelContractTests(unittest.TestCase):
    def test_non_integer_levels_are_not_stored(self):
        invalid = (
            True,
            False,
            1.0,
            1.5,
            None,
            "1",
            b"1",
            _Level(1),
            float("nan"),
            float("inf"),
            float("-inf"),
        )
        for level in invalid:
            system = _system()
            before = _counts(system)
            with self.subTest(level=level):
                with self.assertRaisesRegex(TypeError, "prediction level must be an int"):
                    system.generate_prediction(level, {})
                self.assertEqual(_counts(system), before)

    def test_integer_levels_outside_the_buckets_are_not_stored(self):
        system = _system()
        del system.predictions[4]
        before = _counts(system)
        for level in (-1, 5, 4):
            with self.subTest(level=level):
                with self.assertRaisesRegex(
                    ValueError, "prediction level must be a hierarchical level"
                ):
                    system.generate_prediction(level, {})
                self.assertEqual(_counts(system), before)

    def test_non_dict_context_is_not_stored(self):
        invalid = (None, "object", b"object", True, False, [], (), _Context(object="x"))
        for context in invalid:
            system = _system()
            before = _counts(system)
            with self.subTest(context=type(context).__name__):
                with self.assertRaisesRegex(TypeError, "prediction context must be a dict"):
                    system.generate_prediction(0, context)
                self.assertEqual(_counts(system), before)

    def test_valid_levels_keep_the_measured_text_and_confidence(self):
        system = _system()
        expected = {
            0: ("sensory_features", 0.5),
            1: ("detected_features", 0.6),
            2: ("intermediate_representation", 0.7),
            3: ("intermediate_representation", 0.8),
            4: ("intermediate_representation", 0.9),
        }
        for level, pair in expected.items():
            prediction = system.generate_prediction(level, {})
            with self.subTest(level=level):
                self.assertEqual((prediction.predicted_value, prediction.confidence), pair)
                self.assertEqual(prediction.level, level)
                self.assertEqual(len(system.predictions[level]), 1)
        self.assertEqual(system.total_predictions, 5)
        for other in range(5):
            self.assertEqual(len(system.predictions[other]), 1)

    def test_world_model_abstract_path_still_reads_a_real_dict(self):
        system = _system()
        system.world_model = object()
        scene = system.generate_prediction(2, {"scene": "hall"})
        obj = system.generate_prediction(2, {"object": "cup"})
        other = system.generate_prediction(2, {"label": "none"})
        self.assertEqual(scene.predicted_value, "expected_scene_type")
        self.assertEqual(obj.predicted_value, "expected_object_category")
        self.assertEqual(other.predicted_value, "abstract_concept")
        self.assertEqual(scene.confidence, 0.7)
        self.assertEqual(len(system.predictions[2]), 3)
        self.assertEqual(system.total_predictions, 3)

    def test_rejection_does_not_block_a_later_valid_prediction(self):
        system = _system()
        with self.assertRaises(TypeError):
            system.generate_prediction(True, {})
        prediction = system.generate_prediction(0, {})
        self.assertEqual(prediction.predicted_value, "sensory_features")
        self.assertEqual(system.total_predictions, 1)
        self.assertEqual(len(system.predictions[0]), 1)
        self.assertEqual(len(system.predictions[1]), 0)

    @settings(max_examples=25, deadline=None)
    @given(st.integers(min_value=0, max_value=4), st.dictionaries(st.text(max_size=8), st.integers(), max_size=3))
    def test_exact_levels_and_dicts_record_one_prediction(self, level, context):
        system = _system()
        prediction = system.generate_prediction(level, context)
        self.assertEqual(prediction.level, level)
        self.assertIs(type(prediction.level), int)
        self.assertEqual(system.total_predictions, 1)
        self.assertEqual(len(system.predictions[level]), 1)


class PredictiveWeightContractTests(unittest.TestCase):
    def test_non_real_weights_raise_before_a_product(self):
        system = _system()
        error = _error()
        invalid = (True, False, None, "0.5", b"0.5", [], {}, object())
        for weight in invalid:
            with self.subTest(weight=weight):
                with self.assertRaisesRegex(TypeError, "attention_weight must be a real number"):
                    system.precision_weighting(error, weight)

    def test_non_finite_and_out_of_range_weights_raise(self):
        system = _system()
        error = _error()
        invalid = (float("nan"), float("inf"), float("-inf"), -0.1, 1.1, 2, -1, 10**6)
        for weight in invalid:
            with self.subTest(weight=weight):
                with self.assertRaisesRegex(
                    ValueError, "attention_weight must be a finite real in \\[0, 1\\]"
                ):
                    system.precision_weighting(error, weight)

    def test_in_range_weights_scale_the_magnitude(self):
        system = _system()
        error = _error(1.0)
        self.assertEqual(system.precision_weighting(error), 1.0)
        self.assertEqual(system.precision_weighting(error, 0), 0.0)
        self.assertEqual(system.precision_weighting(error, 1), 1.0)
        self.assertEqual(system.precision_weighting(error, 0.25), 0.25)
        self.assertEqual(system.precision_weighting(error, Fraction(1, 2)), 0.5)
        self.assertEqual(system.precision_weighting(error, -0.0), 0.0)
        zero = _error(0.0)
        self.assertEqual(system.precision_weighting(zero, 0.4), 0.0)

    @settings(max_examples=40, deadline=None)
    @given(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
    def test_finite_unit_interval_weights_match_the_product(self, weight):
        system = _system()
        self.assertEqual(system.precision_weighting(_error(1.0), weight), weight)
        self.assertTrue(math.isfinite(weight))


if __name__ == "__main__":
    unittest.main()
