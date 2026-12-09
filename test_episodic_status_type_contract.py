"""Contrato: search_episodes(status) só aceita str, antes da query e do limite.

Na base 411c32b o status vai ao SQL sem guarda de tipo. 1, True, None,
b"closed", NaN e np.bytes_ devolvem lista vazia. list levanta
ProgrammingError do sqlite. "closed", "open", o default, subclasse de str
e np.str_ devolvem o episódio correspondente. Query e limit já eram
validados; status não.

Hipóteses:
- H1: não-str já levantava TypeError "status must be str". Falsifica se a
  chamada devolve lista ou outro erro.
- H2: não-str verdadeiro seleciona "open" ou "closed". Falsifica se 1, True
  ou b"closed" não devolvem esses episódios.
- H3: não-str falso significa o default "closed". Falsifica se 0, None ou
  False deixam de devolver o fechado sem erro e passam a TypeError.
- H4: "closed", "open", default, subclasse de str e np.str_ preservam o
  caminho já medido. Sobrevive se esses controles passam antes e depois.
- H5: checar status depois da query e do limite bastaria. Falsifica se um
  status inválido com query vazia, query que não é str, ou limite inválido
  levanta o erro desses argumentos em vez de "status must be str".
- H6: flag inválido deixa de ser o primeiro erro quando status também é
  inválido. Falsifica se include_current_open=1 com status=1 ainda levanta
  "include_current_open must be bool".
"""
import math
import unittest

import numpy as np
from hypothesis import given, settings, strategies as st

from core.cognitivo.episodic_memory import RealEpisodicMemory


class _Str(str):
    pass


RECALL = "remember the last time"
OPEN_TITLE = "Q: remember the last time"
_INVALID_STATUS = (
    1,
    0,
    -1,
    True,
    False,
    None,
    1.5,
    0.0,
    -0.0,
    b"closed",
    b"open",
    b"",
    bytearray(b"closed"),
    [],
    {},
    (),
    float("nan"),
    float("inf"),
    float("-inf"),
    math.nan,
    np.bytes_(b"closed"),
    np.bytes_(b""),
)


def _memory():
    memory = RealEpisodicMemory(":memory:")
    closed = memory.start_episode(RECALL)
    memory.close_episode(closed)
    opened = memory.start_episode(OPEN_TITLE, trigger_query=RECALL, importance=0.7)
    return memory, closed, opened


def _ids(episodes):
    return [episode.episode_id for episode in episodes]


class EpisodicStatusTypeContractTests(unittest.TestCase):
    def test_exact_str_selects_closed_or_open(self):
        memory, closed, opened = _memory()
        try:
            default = _ids(memory.search_episodes(RECALL, limit=3))
            explicit_closed = _ids(memory.search_episodes(RECALL, limit=3, status="closed"))
            explicit_open = _ids(memory.search_episodes(RECALL, limit=3, status="open"))
            subclass_closed = _ids(memory.search_episodes(RECALL, limit=3, status=_Str("closed")))
            subclass_open = _ids(memory.search_episodes(RECALL, limit=3, status=_Str("open")))
            numpy_closed = _ids(memory.search_episodes(RECALL, limit=3, status=np.str_("closed")))
            self.assertEqual(default, [closed])
            self.assertEqual(explicit_closed, [closed])
            self.assertEqual(explicit_open, [opened])
            self.assertEqual(subclass_closed, [closed])
            self.assertEqual(subclass_open, [opened])
            self.assertEqual(numpy_closed, [closed])
            self.assertEqual(_ids(memory.search_episodes(RECALL, limit=3, status="OPEN")), [])
            self.assertEqual(_ids(memory.search_episodes(RECALL, limit=3, status="")), [])
            self.assertEqual(_ids(memory.search_episodes(RECALL, limit=3, status=" closed")), [])
            self.assertEqual(memory.current_episode_id, opened)
        finally:
            memory.close()

    def test_exact_str_still_validates_query_and_limit(self):
        memory, closed, opened = _memory()
        try:
            for status in ("closed", "open", _Str("closed"), np.str_("open")):
                with self.subTest(status=repr(status)):
                    with self.assertRaisesRegex(ValueError, "query must be non-empty"):
                        memory.search_episodes("", status=status)
                    with self.assertRaisesRegex(TypeError, "query must be a string"):
                        memory.search_episodes(False, status=status)
                    with self.assertRaisesRegex(TypeError, "limit must be an integer"):
                        memory.search_episodes(RECALL, status=status, limit=True)
                    with self.assertRaisesRegex(ValueError, "limit must be non-negative"):
                        memory.search_episodes(RECALL, status=status, limit=-1)
            self.assertEqual(_ids(memory.search_episodes(RECALL, limit=3)), [closed])
            self.assertEqual(memory.current_episode_id, opened)
        finally:
            memory.close()

    def test_invalid_flag_stays_ahead_of_invalid_status(self):
        memory, closed, opened = _memory()
        try:
            with self.assertRaisesRegex(TypeError, "include_current_open must be bool"):
                memory.search_episodes(RECALL, limit=3, status=1, include_current_open=1)
            self.assertEqual(_ids(memory.search_episodes(RECALL, limit=3)), [closed])
            self.assertEqual(memory.current_episode_id, opened)
        finally:
            memory.close()

    def test_non_str_status_does_not_return_a_list(self):
        for status in _INVALID_STATUS:
            memory, closed, opened = _memory()
            try:
                with self.subTest(status=repr(status)):
                    with self.assertRaisesRegex(TypeError, "status must be str"):
                        memory.search_episodes(RECALL, limit=3, status=status)
                    self.assertEqual(_ids(memory.search_episodes(RECALL, limit=3)), [closed])
                    self.assertEqual(memory.current_episode_id, opened)
            finally:
                memory.close()

    def test_non_str_is_rejected_before_query_and_limit(self):
        cases = (
            {"query": "", "status": 1},
            {"query": False, "status": None},
            {"query": RECALL, "limit": True, "status": 0},
            {"query": RECALL, "limit": -1, "status": float("nan")},
            {"query": RECALL, "status": b"open", "include_current_open": True},
            {"query": RECALL, "status": ["closed"]},
        )
        for kwargs in cases:
            memory, closed, opened = _memory()
            try:
                with self.subTest(**{key: repr(value) for key, value in kwargs.items()}):
                    with self.assertRaisesRegex(TypeError, "status must be str"):
                        memory.search_episodes(**kwargs)
                    self.assertEqual(_ids(memory.search_episodes(RECALL, limit=3)), [closed])
                    self.assertEqual(memory.current_episode_id, opened)
            finally:
                memory.close()

    @settings(max_examples=25, deadline=None)
    @given(
        st.one_of(
            st.none(),
            st.booleans(),
            st.integers(),
            st.floats(allow_nan=True, allow_infinity=True),
            st.binary(max_size=8),
            st.lists(st.text(max_size=4), max_size=2),
            st.dictionaries(st.text(max_size=4), st.integers(), max_size=1),
            st.sampled_from((np.bytes_(b"closed"), np.bytes_(b""))),
        ).filter(lambda value: not isinstance(value, str))
    )
    def test_generated_non_str_status_does_not_search(self, status):
        memory, closed, opened = _memory()
        try:
            with self.assertRaisesRegex(TypeError, "status must be str"):
                memory.search_episodes(RECALL, limit=3, status=status)
            self.assertEqual(_ids(memory.search_episodes(RECALL, limit=3)), [closed])
            self.assertEqual(memory.current_episode_id, opened)
        finally:
            memory.close()


if __name__ == "__main__":
    unittest.main()
