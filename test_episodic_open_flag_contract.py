"""Contrato: search_episodes(include_current_open) só aceita bool exato.

Na base c7fa7ef o flag passa por ``is not True``. 1, "false", NaN, infinito
e None devolvem só os fechados, o mesmo que False. True anexa o aberto
corrente quando a busca fechada o deixa de fora. Query e limit já eram
validados depois; o flag não.

Hipóteses:
- H1: não-bool já levantava TypeError. Falsifica se a chamada devolve lista.
- H2: não-bool verdadeiro anexa o aberto. Falsifica se 1 ou "true" ficam só
  com o fechado.
- H3: não-bool falso significa ausência do flag. Falsifica se 0, None ou ""
  deixam de devolver a lista fechada sem erro.
- H4: True, False e o default preservam o caminho já medido. Sobrevive se
  esses controles passam antes e depois.
- H5: checar o flag depois da query e do limite bastaria. Falsifica se um
  flag inválido com query vazia, query que não é str, ou limite inválido
  levanta o erro desses argumentos em vez de "include_current_open must be bool".
"""
import math
import unittest

import numpy as np
from hypothesis import given, settings, strategies as st

from core.cognitivo.episodic_memory import RealEpisodicMemory


class _Truthy:
    def __bool__(self):
        return True


class _Falsy:
    def __bool__(self):
        return False


class _Int(int):
    pass


RECALL = "remember the last time"
OPEN_TITLE = "Q: remember the last time"
_INVALID_FLAGS = (
    1,
    0,
    -1,
    1.5,
    0.0,
    -0.0,
    "false",
    "true",
    "",
    None,
    [],
    {},
    (),
    b"",
    b"1",
    bytearray(),
    float("nan"),
    float("inf"),
    float("-inf"),
    math.nan,
    _Truthy(),
    _Falsy(),
    _Int(1),
    _Int(0),
    np.True_,
    np.False_,
)


def _memory():
    memory = RealEpisodicMemory(":memory:")
    closed = memory.start_episode(RECALL)
    memory.close_episode(closed)
    opened = memory.start_episode(OPEN_TITLE, trigger_query=RECALL, importance=0.7)
    return memory, closed, opened


def _ids(episodes):
    return [episode.episode_id for episode in episodes]


class EpisodicOpenFlagContractTests(unittest.TestCase):
    def test_exact_bool_appends_only_for_true(self):
        memory, closed, opened = _memory()
        try:
            default = _ids(memory.search_episodes(RECALL, limit=3))
            explicit_false = _ids(memory.search_episodes(RECALL, limit=3, include_current_open=False))
            explicit_true = memory.search_episodes(RECALL, limit=3, include_current_open=True)
            self.assertEqual(default, [closed])
            self.assertEqual(explicit_false, [closed])
            self.assertEqual(
                [(episode.episode_id, episode.title, episode.trigger_query, episode.importance, episode.status)
                 for episode in explicit_true],
                [(closed, RECALL, None, 0.6, "closed"), (opened, OPEN_TITLE, RECALL, 0.7, "open")],
            )
            self.assertEqual(memory.current_episode_id, opened)
        finally:
            memory.close()

    def test_exact_bool_still_validates_query_and_limit(self):
        memory, closed, opened = _memory()
        try:
            for flag in (True, False):
                with self.subTest(flag=flag):
                    with self.assertRaisesRegex(ValueError, "query must be non-empty"):
                        memory.search_episodes("", include_current_open=flag)
                    with self.assertRaisesRegex(TypeError, "query must be a string"):
                        memory.search_episodes(False, include_current_open=flag)
                    with self.assertRaisesRegex(TypeError, "limit must be an integer"):
                        memory.search_episodes(RECALL, limit=True, include_current_open=flag)
                    with self.assertRaisesRegex(ValueError, "limit must be non-negative"):
                        memory.search_episodes(RECALL, limit=-1, include_current_open=flag)
            self.assertEqual(_ids(memory.search_episodes(RECALL, limit=3)), [closed])
            self.assertEqual(memory.current_episode_id, opened)
        finally:
            memory.close()

    def test_non_bool_flag_does_not_return_closed_only(self):
        for flag in _INVALID_FLAGS:
            memory, closed, opened = _memory()
            try:
                with self.subTest(flag=flag):
                    with self.assertRaisesRegex(TypeError, "include_current_open must be bool"):
                        memory.search_episodes(RECALL, limit=3, include_current_open=flag)
                    self.assertEqual(_ids(memory.search_episodes(RECALL, limit=3)), [closed])
                    self.assertEqual(memory.current_episode_id, opened)
                    again = _ids(memory.search_episodes(RECALL, limit=3, include_current_open=True))
                    self.assertEqual(again, [closed, opened])
            finally:
                memory.close()

    def test_non_bool_is_rejected_before_query_and_limit(self):
        cases = (
            {"query": "", "include_current_open": 1},
            {"query": False, "include_current_open": "false"},
            {"query": RECALL, "limit": True, "include_current_open": 0},
            {"query": RECALL, "limit": -1, "include_current_open": float("nan")},
            {"query": RECALL, "status": "open", "include_current_open": np.True_},
        )
        for kwargs in cases:
            memory, closed, opened = _memory()
            try:
                with self.subTest(**{key: repr(value) for key, value in kwargs.items()}):
                    with self.assertRaisesRegex(TypeError, "include_current_open must be bool"):
                        memory.search_episodes(**kwargs)
                    self.assertEqual(_ids(memory.search_episodes(RECALL, limit=3)), [closed])
                    self.assertEqual(memory.current_episode_id, opened)
            finally:
                memory.close()

    @settings(max_examples=25, deadline=None)
    @given(
        st.one_of(
            st.none(),
            st.integers(),
            st.floats(allow_nan=True, allow_infinity=True),
            st.text(max_size=12),
            st.binary(max_size=4),
            st.lists(st.integers(), max_size=2),
            st.builds(_Int, st.integers(min_value=0, max_value=2)),
            st.sampled_from((np.True_, np.False_)),
        ).filter(lambda value: type(value) is not bool)
    )
    def test_generated_non_bool_flags_do_not_search(self, flag):
        memory, closed, opened = _memory()
        try:
            with self.assertRaisesRegex(TypeError, "include_current_open must be bool"):
                memory.search_episodes(RECALL, limit=3, include_current_open=flag)
            self.assertEqual(_ids(memory.search_episodes(RECALL, limit=3)), [closed])
            self.assertEqual(memory.current_episode_id, opened)
        finally:
            memory.close()


if __name__ == "__main__":
    unittest.main()
