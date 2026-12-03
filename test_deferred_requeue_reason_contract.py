"""Contrato: requeue recusa reason que não é str antes de mudar a fila.

enqueue já rejeita esses valores com ValueError. Na base medida, requeue
ainda devolve True: True, 1, 1.5, bytes, NaN e ±infinito viram last_reason;
False, 0, None, lista e dict vazios preservam o texto e mesmo assim reinserem.
O snapshot exige last_reason str e o JSON recusa NaN.

Hipóteses:
- H1: não-str já levantava ValueError. Falsifica se requeue devolve sem erro.
- H2: não-str falso significa "sem razão nova", como a string vazia. Não adotada:
  enqueue recusa os mesmos valores e "" é a razão vazia.
- H3: a tarefa não volta à fila quando a razão é inválida. Falsifica se o
  snapshot passa a listá-la ou se a fila cheia incrementa discarded.
- H4: str, str vazia, subclasse de str e a segunda reinserção continuam como
  estão. Sobrevive se esses controles passam antes e depois.
- H5: checar o tipo depois de decidir o descarte bastaria. Descartada: o
  verdadeiro não-str já gravava last_reason e a fila cheia já descartava.
"""
import unittest

from hypothesis import given, settings, strategies as st

from core.deferred_task_queue import DeferredTaskQueue


class _Reason(str):
    """Subclasse de str. enqueue aceita; requeue deve aceitar o mesmo objeto."""


def _in_flight(reason="orig", **kwargs):
    queue = DeferredTaskQueue(**kwargs)
    queue.enqueue("pending", priority=1, reason=reason)
    task = queue.recheck_and_pop(False)
    return queue, task


def _observe(queue, task):
    snapshot = queue.export_snapshot()
    return (
        queue.statistics(),
        task.last_reason,
        [(item["task_id"], item["last_reason"]) for item in snapshot["tasks"]],
    )


class DeferredRequeueReasonContractTests(unittest.TestCase):
    def test_non_string_reasons_do_not_requeue_or_change_state(self):
        invalid = (
            True,
            False,
            1,
            0,
            1.5,
            None,
            b"wait",
            bytearray(b"wait"),
            [],
            {},
            (),
            float("nan"),
            float("inf"),
            float("-inf"),
        )
        for reason in invalid:
            queue, task = _in_flight()
            before = _observe(queue, task)
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ValueError, "reason deve ser string"):
                    queue.requeue(task, reason)
                self.assertEqual(_observe(queue, task), before)
                self.assertEqual(queue.export_snapshot()["tasks"], [])

    def test_invalid_reason_on_a_full_queue_does_not_count_as_discard(self):
        queue = DeferredTaskQueue(max_size=1)
        queued = queue.enqueue("flight", priority=1, reason="orig")
        flying = queue.recheck_and_pop(False)
        self.assertIs(flying, queued)
        queue.enqueue("pending", priority=2, reason="stay")
        before = _observe(queue, flying)
        with self.assertRaisesRegex(ValueError, "reason deve ser string"):
            queue.requeue(flying, True)
        self.assertEqual(_observe(queue, flying), before)
        self.assertEqual(before[0]["discarded"], 0)
        self.assertEqual(queue.export_snapshot()["tasks"][0]["last_reason"], "stay")

    def test_invalid_reason_is_not_reported_as_an_ignored_task(self):
        queue = DeferredTaskQueue()
        task = queue.enqueue("pending", priority=1, reason="orig")
        before = _observe(queue, task)
        with self.assertRaisesRegex(ValueError, "reason deve ser string"):
            queue.requeue(task, None)
        self.assertEqual(_observe(queue, task), before)
        self.assertEqual(queue.export_snapshot()["tasks"][0]["prompt"], "pending")

    def test_text_reason_empty_reason_and_string_subclass_keep_current_behavior(self):
        queue, task = _in_flight()
        self.assertTrue(queue.requeue(task, "retry"))
        self.assertEqual(task.last_reason, "retry")
        self.assertFalse(queue.requeue(task, "again"))
        self.assertEqual(task.last_reason, "retry")
        exported = queue.export_snapshot()
        self.assertEqual(exported["tasks"][0]["last_reason"], "retry")
        self.assertIn('"last_reason":"retry"', queue.export_snapshot(as_json=True))

        blank, blank_task = _in_flight()
        self.assertTrue(blank.requeue(blank_task, ""))
        self.assertEqual(blank_task.last_reason, "orig")

        subclass, subclass_task = _in_flight()
        value = _Reason("novo")
        self.assertTrue(subclass.requeue(subclass_task, value))
        self.assertIs(subclass_task.last_reason, value)

    def test_ignored_task_with_a_string_reason_stays_ignored(self):
        queue = DeferredTaskQueue()
        task = queue.enqueue("pending", priority=1, reason="orig")
        self.assertFalse(queue.requeue(task, "later"))
        self.assertEqual(task.last_reason, "orig")
        self.assertEqual(queue.statistics()["discarded"], 0)

    @settings(max_examples=30, deadline=None)
    @given(st.text(max_size=24))
    def test_text_reasons_requeue_once_without_coercion(self, reason):
        queue, task = _in_flight()
        self.assertTrue(queue.requeue(task, reason))
        self.assertEqual(task.last_reason, reason or "orig")
        self.assertIsInstance(task.last_reason, str)
        pending = queue.export_snapshot()["tasks"]
        self.assertEqual(pending[0]["last_reason"], task.last_reason)
        self.assertFalse(queue.requeue(task, reason))

    @settings(max_examples=30, deadline=None)
    @given(
        st.one_of(
            st.none(),
            st.booleans(),
            st.integers(),
            st.floats(allow_nan=True, allow_infinity=True),
            st.binary(max_size=8),
            st.lists(st.integers(), max_size=3),
        )
    )
    def test_generated_non_strings_leave_the_in_flight_task_untouched(self, reason):
        queue, task = _in_flight()
        before = _observe(queue, task)
        with self.assertRaisesRegex(ValueError, "reason deve ser string"):
            queue.requeue(task, reason)
        self.assertEqual(_observe(queue, task), before)


if __name__ == "__main__":
    unittest.main()
