"""Contrato: as_json e replace só são bool exato, antes de serializar ou restaurar.

Na base medida, export_snapshot e restore_snapshot usam a verdade Python.
1, "false", NaN e infinito serializam ou substituem a fila; 0, "" e None
devolvem o dict ou mesclam. "false" apaga as tarefas pendentes. O retorno
replaced ecoa o valor recebido.

Hipóteses:
- H1: não-bool já levantava TypeError. Falsifica se a chamada devolve.
- H2: não-bool verdadeiro significa JSON ou substituição. Não adotada:
  a string "false" é verdadeira e apaga a fila.
- H3: não-bool falso significa dict ou mescla. Falsifica se 0, None ou ""
  mudam o formato ou o conjunto de tarefas.
- H4: True, False, o default e um JSON válido preservam o caminho já medido.
  Sobrevive se esses controles passam antes e depois.
- H5: checar o flag depois de decodificar bastaria. Descartada: replace
  verdadeiro com payload ilegível já era ValueError de JSON, e replace
  verdadeiro com tarefa em voo já era a recusa de substituição.
"""
import json
import math
import unittest

from hypothesis import given, settings, strategies as st

from core.deferred_task_queue import DeferredTaskQueue


class _Truthy:
    def __bool__(self):
        return True


class _Falsy:
    def __bool__(self):
        return False


class _Int(int):
    pass


def _payload(prompt="new"):
    source = DeferredTaskQueue()
    source.enqueue(prompt, priority=2, reason="in")
    return source.export_snapshot()


def _pending(queue):
    payload = queue.export_snapshot()
    tasks = [
        (item["task_id"], item["prompt"], item["last_reason"])
        for item in payload["tasks"]
    ]
    return payload["schema"], payload["statistics"], tasks, queue.statistics()


_INVALID_FLAGS = (
    1,
    0,
    1.5,
    0.0,
    "false",
    "true",
    "",
    None,
    [],
    {},
    (),
    b"",
    bytearray(),
    float("nan"),
    float("inf"),
    float("-inf"),
    math.nan,
    _Truthy(),
    _Falsy(),
    _Int(1),
    _Int(0),
)


class DeferredSnapshotFlagContractTests(unittest.TestCase):
    def test_exact_bool_export_and_restore(self):
        queue = DeferredTaskQueue()
        queue.enqueue("old", priority=1, reason="keep")
        as_dict = queue.export_snapshot(as_json=False)
        self.assertIsInstance(as_dict, dict)
        self.assertEqual(as_dict["schema"], DeferredTaskQueue.SNAPSHOT_SCHEMA)
        self.assertEqual(as_dict["tasks"][0]["prompt"], "old")
        self.assertEqual(queue.export_snapshot()["tasks"], as_dict["tasks"])

        encoded = queue.export_snapshot(as_json=True)
        self.assertIsInstance(encoded, str)
        self.assertEqual(json.loads(encoded)["tasks"][0]["prompt"], "old")
        self.assertNotIn(" ", encoded)

        merged = DeferredTaskQueue()
        merged.enqueue("old", priority=1, reason="keep")
        merged_result = merged.restore_snapshot(_payload("new"), replace=False)
        self.assertIs(merged_result["replaced"], False)
        self.assertEqual(
            [item["prompt"] for item in merged.export_snapshot()["tasks"]],
            ["new", "old"],
        )

        replaced = DeferredTaskQueue()
        replaced.enqueue("old", priority=1, reason="keep")
        replaced_result = replaced.restore_snapshot(_payload("new"), replace=True)
        self.assertIs(replaced_result["replaced"], True)
        self.assertEqual(
            [item["prompt"] for item in replaced.export_snapshot()["tasks"]],
            ["new"],
        )

    def test_invalid_json_with_exact_false_does_not_mutate(self):
        queue = DeferredTaskQueue()
        queue.enqueue("old", priority=1, reason="keep")
        before = _pending(queue)
        with self.assertRaisesRegex(ValueError, "JSON"):
            queue.restore_snapshot("not-json", replace=False)
        self.assertEqual(_pending(queue), before)
        self.assertEqual(queue.export_snapshot()["tasks"][0]["prompt"], "old")

    def test_exact_true_replace_still_refuses_in_flight(self):
        queue = DeferredTaskQueue()
        flying = queue.enqueue("old", priority=1, reason="keep")
        self.assertIs(queue.recheck_and_pop(False), flying)
        before = queue.statistics()
        with self.assertRaisesRegex(ValueError, "em voo"):
            queue.restore_snapshot(_payload("new"), replace=True)
        self.assertEqual(queue.statistics(), before)
        self.assertIn(flying.task_id, queue._in_flight)
        self.assertEqual(queue.export_snapshot()["tasks"], [])

    def test_non_bool_as_json_does_not_serialize(self):
        for flag in _INVALID_FLAGS:
            queue = DeferredTaskQueue()
            queue.enqueue("old", priority=1, reason="keep")
            before = _pending(queue)
            with self.subTest(flag=flag):
                with self.assertRaisesRegex(TypeError, "as_json deve ser bool"):
                    queue.export_snapshot(as_json=flag)
                self.assertEqual(_pending(queue), before)
                self.assertEqual(queue.export_snapshot()["tasks"][0]["prompt"], "old")

    def test_non_bool_replace_does_not_restore(self):
        for flag in _INVALID_FLAGS:
            queue = DeferredTaskQueue()
            queue.enqueue("old", priority=1, reason="keep")
            before = _pending(queue)
            with self.subTest(flag=flag):
                with self.assertRaisesRegex(TypeError, "replace deve ser bool"):
                    queue.restore_snapshot(_payload("new"), replace=flag)
                self.assertEqual(_pending(queue), before)
                self.assertEqual(queue.export_snapshot()["tasks"][0]["prompt"], "old")

    def test_invalid_replace_is_rejected_before_snapshot_decode(self):
        queue = DeferredTaskQueue()
        queue.enqueue("old", priority=1, reason="keep")
        before = _pending(queue)
        with self.assertRaisesRegex(TypeError, "replace deve ser bool"):
            queue.restore_snapshot("not-json", replace=1)
        self.assertEqual(_pending(queue), before)

    def test_invalid_replace_with_in_flight_task_is_type_error(self):
        queue = DeferredTaskQueue()
        flying = queue.enqueue("old", priority=1, reason="keep")
        self.assertIs(queue.recheck_and_pop(False), flying)
        with self.assertRaisesRegex(TypeError, "replace deve ser bool"):
            queue.restore_snapshot(_payload("new"), replace="false")
        self.assertIn(flying.task_id, queue._in_flight)
        self.assertEqual(queue.export_snapshot()["tasks"], [])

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
        )
    )
    def test_generated_non_bool_flags_leave_the_queue_untouched(self, flag):
        queue = DeferredTaskQueue()
        queue.enqueue("old", priority=1, reason="keep")
        before = _pending(queue)
        with self.assertRaisesRegex(TypeError, "as_json deve ser bool"):
            queue.export_snapshot(as_json=flag)
        with self.assertRaisesRegex(TypeError, "replace deve ser bool"):
            queue.restore_snapshot(_payload("new"), replace=flag)
        self.assertEqual(_pending(queue), before)
        self.assertEqual(queue.export_snapshot()["tasks"][0]["prompt"], "old")


if __name__ == "__main__":
    unittest.main()
