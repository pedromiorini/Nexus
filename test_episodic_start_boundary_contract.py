"""Contrato: start_episode recusa título, gatilho e importância inválidos; auto_log é bool exato.

Na base e0cf622 a produção ainda grava antes de olhar o tipo. Sonda local,
CPython 3.11.18, RealEpisodicMemory(":memory:"):

- title vazio, subclasse de str, np.str_ e texto longo (cortado em 200) gravam.
- title bytes grava BLOB. title lista é ProgrammingError do sqlite, sem linha.
- title bool, int e None são TypeError de subscript, sem linha.
- importance True vira 1.0; False vira 0.0; "0.5" e "" viram valor sqlite;
  NaN vira NULL; ±infinito grava; None vira NULL; bytes e np.float32/np.int64
  gravam BLOB. int pequeno grava real. 10**20 é OverflowError do sqlite, sem linha.
- trigger_query 1 e True viram texto "1"; bytes vira BLOB; "" grava.
- auto_log 1, 0, None e "false" abrem o episódio igual a True. No close, 1
  fecha. O constitutional_log não é chamado.

Hipóteses:
- H1: não-str em title já levantava TypeError "title must be str" e não gravava.
  Falsifica se a chamada grava ou se a mensagem é outra.
- H2: trigger_query que não é str nem None já era TypeError antes do INSERT.
  Falsifica se 1, True ou bytes viram texto ou BLOB.
- H3: bool, texto, None, NaN e infinito em importance já eram erro e não
  gravavam. Falsifica se a linha existe.
- H4: int finito, float finito, vazio, subclasse de str, np.str_, np.float64,
  truncamento em 200, importance negativa ou acima de 1, e 10**20
  (OverflowError, sem linha) preservam o caminho já medido.
- H5: auto_log não-bool já era TypeError antes de abrir ou fechar. Falsifica
  se 1 abre ou se 1 fecha.
- H6: checar depois do INSERT bastaria. Falsifica se um argumento inválido
  incrementa episodes_created ou deixa linha. A ordem é title, trigger_query,
  importance, auto_log: o primeiro inválido é o erro, e os seguintes não
  chegam a ser avaliados.
"""
import math
import unittest

import numpy as np
from hypothesis import given, settings, strategies as st

from core.cognitivo.episodic_memory import RealEpisodicMemory


class _Str(str):
    pass


class _Int(int):
    pass


_BAD_TITLES = (
    True,
    False,
    None,
    0,
    1,
    b"abc",
    b"",
    bytearray(b"a"),
    ["a"],
    {"a": 1},
    (),
    np.bytes_(b"a"),
    np.float64(1.0),
)

_BAD_TRIGGERS = (
    1,
    0,
    True,
    False,
    b"q",
    b"",
    bytearray(b"q"),
    ["q"],
    1.5,
    float("nan"),
    np.bytes_(b"q"),
)

_BAD_IMPORTANCE_TYPE = (
    True,
    False,
    None,
    "0.5",
    "",
    "x",
    b"1",
    [],
    (),
    complex(1),
    np.float32(0.25),
    np.int64(2),
    np.True_,
)

_BAD_IMPORTANCE_VALUE = (
    float("nan"),
    float("inf"),
    float("-inf"),
    math.nan,
)

_BAD_AUTO_LOG = (
    1,
    0,
    None,
    "false",
    "true",
    "",
    [],
    np.True_,
    np.False_,
)


def _count(memory):
    return memory.conn.execute("SELECT COUNT(*) FROM episodic_memories").fetchone()[0]


def _row(memory, episode_id):
    return memory.conn.execute(
        "SELECT title, trigger_query, importance, status FROM episodic_memories WHERE episode_id = ?",
        (episode_id,),
    ).fetchone()


def _opened(memory):
    episode_id = memory.start_episode("kept", trigger_query="q", importance=0.4)
    return episode_id


class EpisodicStartBoundaryContractTests(unittest.TestCase):
    def test_measured_inputs_keep_the_recorded_path(self):
        memory = RealEpisodicMemory(":memory:")
        try:
            default_id = memory.start_episode("alpha")
            empty_id = memory.start_episode("", trigger_query="", importance=0, auto_log=False)
            subclass_id = memory.start_episode(
                _Str("gamma"), trigger_query=_Str("q"), importance=_Int(1), auto_log=True,
            )
            numpy_id = memory.start_episode(np.str_("np"), importance=np.float64(0.25))
            long_title = "x" * 250
            long_id = memory.start_episode(long_title, importance=-1.5, auto_log=False)
            wide_id = memory.start_episode("two", importance=2)
            self.assertEqual(_row(memory, default_id), ("alpha", None, 0.6, "open"))
            self.assertEqual(_row(memory, empty_id), ("", "", 0.0, "open"))
            self.assertEqual(_row(memory, subclass_id), ("gamma", "q", 1.0, "open"))
            self.assertEqual(_row(memory, numpy_id), ("np", None, 0.25, "open"))
            self.assertEqual(_row(memory, long_id), (long_title[:200], None, -1.5, "open"))
            self.assertEqual(_row(memory, wide_id)[2], 2.0)
            self.assertEqual(memory.episodes_created, 6)
            self.assertEqual(memory.current_episode_id, wide_id)
            before = memory.episodes_created
            with self.assertRaises(OverflowError):
                memory.start_episode("huge", importance=10**20)
            self.assertEqual(memory.episodes_created, before)
            self.assertEqual(_count(memory), before)
            memory.close_episode(default_id, auto_log=False)
            memory.close_episode(empty_id, auto_log=True)
            self.assertEqual(_row(memory, default_id)[3], "closed")
            self.assertEqual(_row(memory, empty_id)[3], "closed")
            self.assertEqual(memory.episodes_closed, 2)
            memory.close_episode(default_id, auto_log=True)
            self.assertEqual(memory.episodes_closed, 2)
            self.assertIsNone(memory.close_episode("missing", auto_log=False))
            bare = RealEpisodicMemory(":memory:")
            try:
                self.assertIsNone(bare.close_episode(auto_log=True))
            finally:
                bare.close()
        finally:
            memory.close()

    def test_non_str_title_is_rejected_before_insert(self):
        for title in _BAD_TITLES:
            memory = RealEpisodicMemory(":memory:")
            try:
                kept = _opened(memory)
                with self.subTest(title=repr(title)):
                    with self.assertRaisesRegex(TypeError, "title must be str"):
                        memory.start_episode(title, trigger_query="q", importance=0.4)
                    self.assertEqual(memory.episodes_created, 1)
                    self.assertEqual(memory.current_episode_id, kept)
                    self.assertEqual(_count(memory), 1)
                    self.assertEqual(_row(memory, kept), ("kept", "q", 0.4, "open"))
            finally:
                memory.close()

    def test_non_str_trigger_is_rejected_before_insert(self):
        for trigger in _BAD_TRIGGERS:
            memory = RealEpisodicMemory(":memory:")
            try:
                kept = _opened(memory)
                with self.subTest(trigger=repr(trigger)):
                    with self.assertRaisesRegex(TypeError, "trigger_query must be str or None"):
                        memory.start_episode("next", trigger_query=trigger, importance=0.4)
                    self.assertEqual(memory.episodes_created, 1)
                    self.assertEqual(memory.current_episode_id, kept)
                    self.assertEqual(_count(memory), 1)
            finally:
                memory.close()

    def test_invalid_importance_type_is_rejected_before_insert(self):
        for importance in _BAD_IMPORTANCE_TYPE:
            memory = RealEpisodicMemory(":memory:")
            try:
                kept = _opened(memory)
                with self.subTest(importance=repr(importance)):
                    with self.assertRaisesRegex(TypeError, "importance must be a finite number"):
                        memory.start_episode("next", importance=importance)
                    self.assertEqual(memory.episodes_created, 1)
                    self.assertEqual(memory.current_episode_id, kept)
                    self.assertEqual(_count(memory), 1)
                    self.assertEqual(_row(memory, kept)[2], 0.4)
            finally:
                memory.close()

    def test_non_finite_importance_is_rejected_before_insert(self):
        for importance in _BAD_IMPORTANCE_VALUE:
            memory = RealEpisodicMemory(":memory:")
            try:
                kept = _opened(memory)
                with self.subTest(importance=repr(importance)):
                    with self.assertRaisesRegex(ValueError, "importance must be a finite number"):
                        memory.start_episode("next", importance=importance)
                    self.assertEqual(memory.episodes_created, 1)
                    self.assertEqual(_count(memory), 1)
                    self.assertEqual(_row(memory, kept)[2], 0.4)
            finally:
                memory.close()

    def test_invalid_auto_log_does_not_open_or_close(self):
        for flag in _BAD_AUTO_LOG:
            memory = RealEpisodicMemory(":memory:")
            try:
                kept = _opened(memory)
                with self.subTest(flag=repr(flag)):
                    with self.assertRaisesRegex(TypeError, "auto_log must be bool"):
                        memory.start_episode("next", auto_log=flag)
                    self.assertEqual(memory.episodes_created, 1)
                    self.assertEqual(_count(memory), 1)
                    self.assertEqual(_row(memory, kept)[3], "open")
                    with self.assertRaisesRegex(TypeError, "auto_log must be bool"):
                        memory.close_episode(kept, auto_log=flag)
                    self.assertEqual(_row(memory, kept)[3], "open")
                    self.assertEqual(memory.episodes_closed, 0)
                    self.assertEqual(memory.current_episode_id, kept)
                    with self.assertRaisesRegex(TypeError, "auto_log must be bool"):
                        memory.close_episode("missing", auto_log=flag)
            finally:
                memory.close()

    def test_title_error_precedes_later_arguments(self):
        memory = RealEpisodicMemory(":memory:")
        try:
            with self.assertRaisesRegex(TypeError, "title must be str"):
                memory.start_episode(b"blob", trigger_query=1, importance=True, auto_log=1)
            self.assertEqual(memory.episodes_created, 0)
            self.assertIsNone(memory.current_episode_id)
            self.assertEqual(_count(memory), 0)
        finally:
            memory.close()

    def test_trigger_error_precedes_importance_and_auto_log(self):
        memory = RealEpisodicMemory(":memory:")
        try:
            with self.assertRaisesRegex(TypeError, "trigger_query must be str or None"):
                memory.start_episode("ok", trigger_query=1, importance=float("nan"), auto_log=None)
            self.assertEqual(memory.episodes_created, 0)
            self.assertEqual(_count(memory), 0)
        finally:
            memory.close()

    def test_importance_error_precedes_auto_log(self):
        memory = RealEpisodicMemory(":memory:")
        try:
            with self.assertRaisesRegex(TypeError, "importance must be a finite number"):
                memory.start_episode("ok", importance="0.5", auto_log=1)
            with self.assertRaisesRegex(ValueError, "importance must be a finite number"):
                memory.start_episode("ok", importance=float("inf"), auto_log=0)
            self.assertEqual(memory.episodes_created, 0)
            self.assertEqual(_count(memory), 0)
        finally:
            memory.close()

    @settings(max_examples=20, deadline=None)
    @given(
        st.one_of(
            st.booleans(),
            st.none(),
            st.integers(),
            st.binary(max_size=8),
            st.lists(st.text(max_size=4), max_size=2),
            st.sampled_from((np.bytes_(b"a"), np.float64(1.0))),
        )
    )
    def test_generated_non_str_title_does_not_insert(self, title):
        memory = RealEpisodicMemory(":memory:")
        try:
            with self.assertRaisesRegex(TypeError, "title must be str"):
                memory.start_episode(title)
            self.assertEqual(memory.episodes_created, 0)
            self.assertEqual(_count(memory), 0)
        finally:
            memory.close()

    @settings(max_examples=20, deadline=None)
    @given(
        st.one_of(
            st.booleans(),
            st.none(),
            st.text(max_size=8),
            st.binary(max_size=4),
            st.floats(allow_nan=True, allow_infinity=True).filter(lambda value: not math.isfinite(value)),
            st.sampled_from((np.float32(0.25), np.int64(2), np.True_)),
        )
    )
    def test_generated_bad_importance_does_not_insert(self, importance):
        memory = RealEpisodicMemory(":memory:")
        try:
            with self.assertRaises(TypeError if isinstance(importance, bool) or not isinstance(importance, float) else ValueError) as caught:
                memory.start_episode("t", importance=importance)
            self.assertIn("importance must be a finite number", str(caught.exception))
            self.assertEqual(memory.episodes_created, 0)
            self.assertEqual(_count(memory), 0)
        finally:
            memory.close()

    @settings(max_examples=15, deadline=None)
    @given(
        st.text(max_size=80),
        st.one_of(st.none(), st.text(max_size=20)),
        st.one_of(
            st.floats(allow_nan=False, allow_infinity=False, width=64),
            st.integers(min_value=-(2**62), max_value=2**62),
        ),
        st.booleans(),
    )
    def test_generated_valid_boundary_still_inserts(self, title, trigger, importance, auto_log):
        memory = RealEpisodicMemory(":memory:")
        try:
            episode_id = memory.start_episode(
                title, trigger_query=trigger, importance=importance, auto_log=auto_log,
            )
            stored_title, stored_trigger, stored_importance, status = _row(memory, episode_id)
            self.assertEqual(stored_title, title[:200])
            self.assertEqual(stored_trigger, trigger)
            self.assertEqual(stored_importance, float(importance))
            self.assertEqual(status, "open")
            self.assertEqual(memory.episodes_created, 1)
            memory.close_episode(episode_id, auto_log=auto_log)
            self.assertEqual(_row(memory, episode_id)[3], "closed")
            self.assertEqual(memory.episodes_closed, 1)
        finally:
            memory.close()


if __name__ == "__main__":
    unittest.main()
