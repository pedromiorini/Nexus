"""Contrato: construct_life_chapter recusa tempos inválidos antes de anexar.

Sonda na base ``f9219e64f5dfb03d881e78efc587c12e60e6a0d2``, CPython 3.11.18,
produção ainda a da base. ``RealNarrativeCoherenceLayer.construct_life_chapter``
grava ``time_period=(start_time, end_time)`` e anexa o capítulo sem guarda.

- ``10.0, 20.0`` e ``0.0, 1.0`` constroem; ``10, 20``, ``5.0, 5.0`` e
  ``-5.0, -1.0`` também.
- ``True``/``False``, NaN, ±infinito, ``\"10\"``, ``None``, lista, ``Decimal``,
  ``numpy.int64``, ``numpy.True_`` e período invertido constroem e anexam.
- ``numpy.float64`` finito constrói.
- ``memory_ids=None`` com tempos válidos levanta ``TypeError`` e não anexa.

Hipóteses:
- H1: tempos inválidos já eram ``ValueError`` antes de criar ou anexar o
  capítulo. Falsifica se a chamada devolve ``LifeChapter`` ou se
  ``life_chapters`` cresce.
- H2: bool já era recusado, apesar de ser subclasse de ``int``. Falsifica
  se ``True`` ou ``False`` constroem capítulo.
- H3: NaN, ±infinito, ``str``, ``None``, recipientes, ``Decimal``,
  ``numpy.int64``, ``numpy.True_`` e período invertido já eram recusados.
  Falsifica se qualquer um desses constrói capítulo.
- H4: ``10.0/20.0``, ``0.0/1.0``, inteiros, período pontual, timestamps
  negativos, subclasse de ``int`` e ``numpy.float64`` finito com
  ``start <= end`` preservam o caminho medido. Falsifica se passam a
  levantar ou se o período gravado muda.
"""
from __future__ import annotations

import math
import unittest
from contextlib import redirect_stdout
from decimal import Decimal
from io import StringIO
from uuid import UUID
from unittest.mock import patch

import numpy as np
from hypothesis import given, settings, strategies as st

from core.cognitivo.narrative_coherence import RealNarrativeCoherenceLayer
from core.constitutional_brain import (
    RealNarrativeCoherenceLayer as FacadeNarrativeCoherenceLayer,
)

_FINITE = "start_time e end_time devem ser números finitos"
_ORDER = "start_time deve ser <= end_time"
_BAD = (
    True,
    False,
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


def _layer():
    with redirect_stdout(StringIO()):
        return RealNarrativeCoherenceLayer()


def _chapter(start_time, end_time, memory_ids=None, title="t"):
    layer = _layer()
    ids = [] if memory_ids is None else memory_ids
    chapter = layer.construct_life_chapter(title, start_time, end_time, ids)
    return layer, chapter, ids


class NarrativeChapterTimesContractTests(unittest.TestCase):
    def test_facade_reexports_the_same_layer_class(self):
        self.assertIs(FacadeNarrativeCoherenceLayer, RealNarrativeCoherenceLayer)

    def test_extraction_cases_keep_measured_chapter(self):
        weights_ids = [1, 2]
        layer = _layer()
        chapter_uuid = UUID("12345678-1234-5678-1234-567812345678")
        with patch(
            "core.cognitivo.narrative_coherence.uuid.uuid4",
            return_value=chapter_uuid,
        ):
            chapter = layer.construct_life_chapter(
                "Turning point", 10.0, 20.0, weights_ids
            )
        self.assertEqual(chapter.chapter_id, str(chapter_uuid))
        self.assertEqual(chapter.title, "Turning point")
        self.assertEqual(chapter.time_period, (10.0, 20.0))
        self.assertIs(chapter.key_memories, weights_ids)
        self.assertIs(layer.life_chapters[-1], chapter)
        weights_ids.append(99)
        self.assertEqual(chapter.key_memories, [1, 2, 99])

        empty = _layer()
        ids = []
        undocumented = empty.construct_life_chapter(
            "Undocumented period", 0.0, 1.0, ids
        )
        self.assertEqual(undocumented.central_theme, "exploration")
        self.assertEqual(undocumented.emotional_tone, "neutral")
        self.assertEqual(undocumented.identity_impact, 0.5)
        self.assertIs(undocumented.key_memories, ids)
        self.assertEqual(undocumented.time_period, (0.0, 1.0))

    def test_valid_ordered_times_keep_stored_period(self):
        for start_time, end_time in ((10, 20), (5.0, 5.0), (-5.0, -1.0)):
            with self.subTest(start_time=start_time, end_time=end_time):
                layer, chapter, _ = _chapter(start_time, end_time)
                self.assertEqual(chapter.time_period, (start_time, end_time))
                self.assertEqual(len(layer.life_chapters), 1)
                self.assertIs(layer.life_chapters[0], chapter)

    def test_invalid_times_are_rejected_before_append(self):
        for bad in _BAD:
            with self.subTest(side="start", value=repr(bad)):
                layer = _layer()
                with self.assertRaises(ValueError) as raised:
                    layer.construct_life_chapter("t", bad, 20.0, [])
                self.assertEqual(str(raised.exception), _FINITE)
                self.assertEqual(layer.life_chapters, [])
            with self.subTest(side="end", value=repr(bad)):
                layer = _layer()
                with self.assertRaises(ValueError) as raised:
                    layer.construct_life_chapter("t", 10.0, bad, [])
                self.assertEqual(str(raised.exception), _FINITE)
                self.assertEqual(layer.life_chapters, [])

    def test_inverted_finite_period_is_rejected_before_append(self):
        for start_time, end_time in ((20.0, 10.0), (0.0, -1.0)):
            with self.subTest(start_time=start_time, end_time=end_time):
                layer = _layer()
                with self.assertRaises(ValueError) as raised:
                    layer.construct_life_chapter("t", start_time, end_time, [])
                self.assertEqual(str(raised.exception), _ORDER)
                self.assertEqual(layer.life_chapters, [])

    def test_int_subclass_ordered_times_still_construct(self):
        class Instant(int):
            pass

        layer, chapter, _ = _chapter(Instant(10), Instant(20))
        self.assertEqual(chapter.time_period, (10, 20))
        self.assertEqual(len(layer.life_chapters), 1)

    def test_numpy_float64_finite_ordered_times_still_construct(self):
        start_time = np.float64(10.0)
        end_time = np.float64(20.0)
        layer, chapter, _ = _chapter(start_time, end_time)
        self.assertEqual(chapter.time_period, (start_time, end_time))
        self.assertEqual(len(layer.life_chapters), 1)

    def test_none_memory_ids_with_valid_times_still_typeerror(self):
        layer = _layer()
        with self.assertRaises(TypeError):
            layer.construct_life_chapter("t", 1.0, 2.0, None)
        self.assertEqual(layer.life_chapters, [])

    @settings(max_examples=20, deadline=None)
    @given(
        st.floats(
            min_value=-1.0e6,
            max_value=1.0e6,
            allow_nan=False,
            allow_infinity=False,
        ),
        st.floats(
            min_value=-1.0e6,
            max_value=1.0e6,
            allow_nan=False,
            allow_infinity=False,
        ),
    )
    def test_generated_ordered_finite_times_are_kept(self, left, right):
        start_time, end_time = (left, right) if left <= right else (right, left)
        layer, chapter, _ = _chapter(start_time, end_time)
        self.assertEqual(chapter.time_period, (start_time, end_time))
        self.assertEqual(len(layer.life_chapters), 1)
        self.assertTrue(math.isfinite(start_time) and math.isfinite(end_time))
        self.assertLessEqual(start_time, end_time)

    @settings(max_examples=20, deadline=None)
    @given(
        st.floats(
            min_value=-1.0e6,
            max_value=1.0e6,
            allow_nan=False,
            allow_infinity=False,
        ),
        st.floats(
            min_value=-1.0e6,
            max_value=1.0e6,
            allow_nan=False,
            allow_infinity=False,
        ),
    )
    def test_generated_inverted_finite_times_are_rejected(self, left, right):
        if left == right:
            start_time, end_time = left + 1.0, right
        elif left > right:
            start_time, end_time = left, right
        else:
            start_time, end_time = right, left
        layer = _layer()
        with self.assertRaises(ValueError) as raised:
            layer.construct_life_chapter("t", start_time, end_time, [])
        self.assertEqual(str(raised.exception), _ORDER)
        self.assertEqual(layer.life_chapters, [])


if __name__ == "__main__":
    unittest.main()
