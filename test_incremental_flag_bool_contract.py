"""Contrato: consolidate_learning só aceita bool exato nos dois flags.

Na base 85d2b17 os flags passam pela verdade Python, depois da busca e do
incremento de total_consolidations:

    new_patterns = self.detect_and_store_patterns() if run_pattern_detection else 0
    if run_decay:
        self.apply_decay(accessed_ids)

Sonda local, produção ainda a da base, dois episódios fechados com o mesmo
conteúdo "solo" (relevância 0,9, importância 0,8) e log presente. O default
e True/True devolvem patterns_detected 1, loja "[PATTERN freq=2] solo" e log
PATTERN_DETECTED, DECAY_APPLIED, LEARNING_CONSOLIDATION. False/False devolve
patterns_detected 0, sem sintético e sem esses dois eventos. 1, "false", NaN,
infinito e um objeto com __bool__ verdadeiro repetem o caminho de True.
0, None e um objeto com __bool__ falso repetem o caminho de False. Nenhum
deles levanta.

Hipóteses:
- H1: não-bool já levantava TypeError com a mensagem do flag. Falsifica se
  a chamada devolve ConsolidationReport.
- H2: não-bool verdadeiro significa ligar o passo. Falsifica se 1, "false"
  ou NaN deixam de gravar o padrão ou o decay.
- H3: não-bool falso significa desligar o passo. Falsifica se 0 ou None
  deixam de pular o passo e passam a TypeError.
- H4: True, False e o default preservam o caminho já medido. Sobrevive se
  esses controles passam antes e depois.
- H5: checar o flag depois da busca bastaria. Falsifica se um flag inválido
  chega a search_episodes ou incrementa total_consolidations.
"""
import math
import unittest
from types import SimpleNamespace

import numpy as np
from hypothesis import given, settings, strategies as st

from core.cognitivo.incremental_learner import RealIncrementalLearner


class _Truthy:
    def __bool__(self):
        return True


class _Falsy:
    def __bool__(self):
        return False


class _Int(int):
    pass


_INVALID = (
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


class _Mem:
    def __init__(self):
        self.stores = []

    def store(self, content, tier, importance):
        self.stores.append((content, tier, importance))
        return len(self.stores)

    def retrieve(self, query, limit=1):
        return []


class _Log:
    def __init__(self):
        self.events = []

    def log_event(self, kind, payload):
        self.events.append((kind, dict(payload)))


class _Book:
    def __init__(self):
        self.searches = []
        self.episodes = [
            SimpleNamespace(episode_id="ep-a", memories=[{
                "id": 1, "content": "solo", "relevance_to_episode": 0.9, "importance": 0.8,
            }]),
            SimpleNamespace(episode_id="ep-b", memories=[{
                "id": 2, "content": "solo", "relevance_to_episode": 0.9, "importance": 0.8,
            }]),
        ]

    def search_episodes(self, status="closed", limit=10):
        self.searches.append((status, limit))
        return list(self.episodes)[:limit]

    def get_episode_memories(self, episode_id):
        for episode in self.episodes:
            if episode.episode_id == episode_id:
                return list(episode.memories)
        return []


def _world():
    book = _Book()
    memory = _Mem()
    log = _Log()
    learner = RealIncrementalLearner(book, memory, log)
    return learner, book, memory, log


def _kinds(log):
    return [kind for kind, _payload in log.events]


def _synthetic(memory):
    return [row[0] for row in memory.stores if str(row[0]).startswith("[PATTERN")]


def _untouched(test, learner, book, memory, log):
    test.assertEqual(book.searches, [])
    test.assertEqual(memory.stores, [])
    test.assertEqual(log.events, [])
    test.assertEqual(learner.total_consolidations, 0)
    test.assertEqual(learner.total_patterns, 0)
    test.assertEqual(learner.total_promotions, 0)
    test.assertEqual(learner.learning_history, [])
    test.assertEqual(learner.pattern_registry, {})


def _full_after(test, learner, book, memory, log):
    report = learner.consolidate_learning()
    test.assertEqual(report.patterns_detected, 1)
    test.assertEqual(report.memories_promoted, 2)
    test.assertEqual(report.total_learning_events, 2)
    test.assertEqual(_synthetic(memory), ["[PATTERN freq=2] solo"])
    test.assertEqual(_kinds(log), ["PATTERN_DETECTED", "DECAY_APPLIED", "LEARNING_CONSOLIDATION"])
    test.assertEqual(book.searches, [("closed", 10)])
    test.assertEqual(learner.total_consolidations, 1)
    test.assertEqual(learner.total_patterns, 1)


class IncrementalFlagBoolContractTests(unittest.TestCase):
    def test_exact_bool_preserves_measured_path(self):
        cases = (
            ({}, ["PATTERN_DETECTED", "DECAY_APPLIED", "LEARNING_CONSOLIDATION"], 1),
            (
                {"run_pattern_detection": True, "run_decay": True},
                ["PATTERN_DETECTED", "DECAY_APPLIED", "LEARNING_CONSOLIDATION"],
                1,
            ),
            ({"run_pattern_detection": False, "run_decay": False}, ["LEARNING_CONSOLIDATION"], 0),
            (
                {"run_pattern_detection": True, "run_decay": False},
                ["PATTERN_DETECTED", "LEARNING_CONSOLIDATION"],
                1,
            ),
            (
                {"run_pattern_detection": False, "run_decay": True},
                ["DECAY_APPLIED", "LEARNING_CONSOLIDATION"],
                0,
            ),
        )
        for kwargs, kinds, patterns in cases:
            learner, book, memory, log = _world()
            with self.subTest(**{key: repr(value) for key, value in kwargs.items()} or {"default": True}):
                report = learner.consolidate_learning(last_n_episodes=10, **kwargs)
                self.assertEqual(report.patterns_detected, patterns)
                self.assertEqual(report.memories_promoted, 2)
                self.assertEqual(report.total_learning_events, 2)
                self.assertEqual(_kinds(log), kinds)
                self.assertEqual(book.searches, [("closed", 10)])
                self.assertEqual(learner.total_consolidations, 1)
                if patterns:
                    self.assertEqual(_synthetic(memory), ["[PATTERN freq=2] solo"])
                    self.assertEqual(learner.total_patterns, 1)
                else:
                    self.assertEqual(_synthetic(memory), [])
                    self.assertEqual(learner.total_patterns, 0)
                found = log.events[-1][1]["patterns_found"]
                self.assertEqual(found, patterns)
                self.assertIs(type(found), int)

    def test_non_bool_pattern_flag_does_not_consolidate(self):
        for flag in _INVALID:
            learner, book, memory, log = _world()
            with self.subTest(flag=flag):
                with self.assertRaisesRegex(TypeError, "run_pattern_detection must be bool"):
                    learner.consolidate_learning(run_pattern_detection=flag, run_decay=True)
                _untouched(self, learner, book, memory, log)
                _full_after(self, learner, book, memory, log)

    def test_non_bool_decay_flag_does_not_consolidate(self):
        for flag in _INVALID:
            learner, book, memory, log = _world()
            with self.subTest(flag=flag):
                with self.assertRaisesRegex(TypeError, "run_decay must be bool"):
                    learner.consolidate_learning(run_pattern_detection=True, run_decay=flag)
                _untouched(self, learner, book, memory, log)
                _full_after(self, learner, book, memory, log)

    def test_pattern_flag_is_checked_before_decay_and_search(self):
        both, book, memory, log = _world()
        with self.assertRaisesRegex(TypeError, "run_pattern_detection must be bool"):
            both.consolidate_learning(run_pattern_detection=1, run_decay=1, last_n_episodes=True)
        _untouched(self, both, book, memory, log)

        pattern_only, book, memory, log = _world()
        with self.assertRaisesRegex(TypeError, "run_pattern_detection must be bool"):
            pattern_only.consolidate_learning(
                run_pattern_detection="false", run_decay=False, last_n_episodes=-1,
            )
        _untouched(self, pattern_only, book, memory, log)

        decay_only, book, memory, log = _world()
        with self.assertRaisesRegex(TypeError, "run_decay must be bool"):
            decay_only.consolidate_learning(
                run_pattern_detection=False, run_decay=np.True_, last_n_episodes=True,
            )
        _untouched(self, decay_only, book, memory, log)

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
    def test_generated_non_bool_pattern_flag_does_not_search(self, flag):
        learner, book, memory, log = _world()
        with self.assertRaisesRegex(TypeError, "run_pattern_detection must be bool"):
            learner.consolidate_learning(run_pattern_detection=flag, run_decay=False)
        _untouched(self, learner, book, memory, log)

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
    def test_generated_non_bool_decay_flag_does_not_search(self, flag):
        learner, book, memory, log = _world()
        with self.assertRaisesRegex(TypeError, "run_decay must be bool"):
            learner.consolidate_learning(run_pattern_detection=False, run_decay=flag)
        _untouched(self, learner, book, memory, log)


if __name__ == "__main__":
    unittest.main()
