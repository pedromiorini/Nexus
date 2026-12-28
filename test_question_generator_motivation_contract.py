"""Contrato: generate_question recusa motivation inválido antes de sortear o tipo.

Sonda na base ``1fb7f8f764861e16efd8d582e8af651f7842770c``, CPython 3.11.18,
produção ainda a da base. ``QuestionGenerator.generate_question`` grava
``motivation`` no ``Question`` sem guarda. O docstring declara o intervalo 0-1.

- default ``0.7``, ``0``, ``1``, ``0.0``, ``1.0`` e ``0.37`` geram pergunta e
  preservam o valor.
- ``True``, ``False``, ``-0.1``, ``1.1``, ``1.5``, NaN, ±infinito, ``\"0.7\"``,
  ``None``, lista, bytes e ``Decimal`` geram pergunta e gravam o valor cru.

Hipóteses:
- H1: motivation inválido já era ``ValueError``
  ``motivation deve ser um número finito em [0, 1]``. Falsifica se a chamada
  devolve ``Question`` ou se a mensagem é outra.
- H2: bool já era recusado, apesar de ``True``/``False`` serem números em
  Python. Falsifica se ``True`` ou ``False`` geram pergunta.
- H3: NaN, ±infinito e valor fora de [0, 1] já eram recusados. Falsifica se
  geram pergunta.
- H4: default, ``0``, ``1``, ``0.0``, ``1.0`` e ``0.37`` preservam o caminho
  medido, inclusive o texto, o tipo sorteado e o pickle da pergunta válida.
  Falsifica se passam a levantar ou se o valor gravado muda.
"""
from __future__ import annotations

import math
import pickle
import unittest
from decimal import Decimal
from unittest.mock import patch
from uuid import UUID

from hypothesis import given, settings, strategies as st

from core.constitutional_brain import QuestionGenerator as FacadeQuestionGenerator
from core.question_generator import Question, QuestionGenerator

_MESSAGE = "motivation deve ser um número finito em [0, 1]"
_GAP = "black holes"
_BAD = (
    True,
    False,
    -0.1,
    1.1,
    1.5,
    float("nan"),
    float("inf"),
    float("-inf"),
    "0.7",
    None,
    [0.7],
    b"0.7",
    Decimal("0.7"),
)


def _generate(motivation=0.7, gap=_GAP):
    generator = QuestionGenerator()
    with (
        patch("core.question_generator.random.choices", return_value=["why"]) as choose,
        patch("core.question_generator.uuid.uuid4", return_value=UUID(int=1)),
        patch("core.question_generator.time.time", return_value=123.5),
    ):
        question = generator.generate_question(gap, motivation=motivation)
    return question, choose


class QuestionGeneratorMotivationContractTests(unittest.TestCase):
    def test_facade_reexports_the_same_generator_class(self):
        self.assertIs(FacadeQuestionGenerator, QuestionGenerator)

    def test_valid_motivation_keeps_generated_question(self):
        expected = (
            (0, 0),
            (1, 1),
            (0.0, 0.0),
            (1.0, 1.0),
            (0.37, 0.37),
        )
        for motivation, stored in expected:
            with self.subTest(motivation=motivation):
                question, choose = _generate(motivation)
                choose.assert_called_once()
                self.assertIs(type(question), Question)
                self.assertEqual(question.question_text, "Why does black holes happen?")
                self.assertEqual(question.question_type, "why")
                self.assertEqual(question.motivation, stored)
                self.assertEqual(question.knowledge_gap, _GAP)
                self.assertEqual(question.timestamp, 123.5)
                self.assertEqual(question.question_id, str(UUID(int=1)))

        generator = QuestionGenerator()
        with (
            patch("core.question_generator.random.choices", return_value=["why"]) as choose,
            patch("core.question_generator.uuid.uuid4", return_value=UUID(int=1)),
            patch("core.question_generator.time.time", return_value=123.5),
        ):
            question = generator.generate_question(_GAP)
        choose.assert_called_once()
        self.assertEqual(question.motivation, 0.7)

    def test_invalid_motivation_is_rejected_before_sampling(self):
        for motivation in _BAD:
            with self.subTest(motivation=repr(motivation)):
                generator = QuestionGenerator()
                with (
                    patch(
                        "core.question_generator.random.choices",
                        return_value=["why"],
                    ) as choose,
                    patch("core.question_generator.uuid.uuid4") as uid,
                    patch("core.question_generator.time.time") as clock,
                ):
                    with self.assertRaises(ValueError) as raised:
                        generator.generate_question(_GAP, motivation=motivation)
                    self.assertEqual(str(raised.exception), _MESSAGE)
                    choose.assert_not_called()
                    uid.assert_not_called()
                    clock.assert_not_called()

    def test_valid_question_survives_pickle_roundtrip(self):
        question, _choose = _generate(0.37)
        restored = pickle.loads(pickle.dumps(question, protocol=4))
        self.assertEqual(restored, question)
        self.assertEqual(restored.motivation, 0.37)

    def test_int_subclass_zero_and_one_still_generate(self):
        class Level(int):
            pass

        for motivation in (Level(0), Level(1)):
            with self.subTest(motivation=motivation):
                question, choose = _generate(motivation)
                choose.assert_called_once()
                self.assertEqual(question.motivation, motivation)

    @settings(max_examples=20, deadline=None)
    @given(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
    def test_generated_unit_interval_motivation_is_kept(self, motivation):
        question, choose = _generate(motivation)
        choose.assert_called_once()
        self.assertEqual(question.motivation, motivation)
        self.assertTrue(math.isfinite(question.motivation))

    @settings(max_examples=20, deadline=None)
    @given(
        st.one_of(
            st.floats(max_value=-1e-12, allow_nan=False, allow_infinity=False),
            st.floats(min_value=1.0 + 1e-12, allow_nan=False, allow_infinity=False),
        )
    )
    def test_generated_out_of_range_motivation_is_rejected(self, motivation):
        generator = QuestionGenerator()
        with patch(
            "core.question_generator.random.choices",
            return_value=["why"],
        ) as choose:
            with self.assertRaises(ValueError) as raised:
                generator.generate_question(_GAP, motivation=motivation)
            self.assertEqual(str(raised.exception), _MESSAGE)
            choose.assert_not_called()


if __name__ == "__main__":
    unittest.main()
