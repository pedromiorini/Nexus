import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

from core.temporal_facts import TemporalFactStore


class Clock:
    def __init__(self, value=100.0):
        self.value = value

    def __call__(self):
        return self.value


class TemporalSQLitePersistenceContract(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "temporal.sqlite3")
        self.clock = Clock()

    def open_store(self, functional=("mora_em",)):
        store = TemporalFactStore(functional_predicates=functional, clock=self.clock,
                                  db_path=self.db_path)
        self.addCleanup(store.close)
        return store

    def test_reopen_replays_append_only_events_and_continues_the_chain(self):
        store = self.open_store()
        first = store.assert_fact("ana", "mora_em", "Curitiba", valid_from=0)
        self.clock.value = 200.0
        second = store.assert_fact("ana", "mora_em", "Lisboa", valid_from=100)
        snapshot = store.export_snapshot()
        head = store.head_hash
        self.assertEqual([event["kind"] for event in snapshot["events"]],
                         ["assert", "close", "assert"])
        self.assertEqual(second.fact_id, "tf-000002")

        store.close()
        reopened = self.open_store()
        self.assertEqual(reopened.export_snapshot(), snapshot)
        self.assertEqual(reopened.head_hash, head)
        self.assertEqual(reopened.history("ana", "mora_em"),
                         store.history("ana", "mora_em"))
        self.assertEqual(reopened.facts_as_of(150)[0].object, "Lisboa")

        self.clock.value = 300.0
        third = reopened.assert_fact("ana", "mora_em", "Porto", valid_from=250)
        self.assertEqual(third.fact_id, "tf-000003")
        events = reopened.export_snapshot()["events"]
        self.assertEqual([event["seq"] for event in events], [1, 2, 3, 4, 5])
        self.assertEqual(events[0]["prev"], "0" * 64)
        self.assertEqual(events[-1]["prev"], events[-2]["hash"])
        self.assertNotEqual(first.fact_id, second.fact_id)

    def test_sqlite_triggers_reject_update_and_delete(self):
        store = self.open_store()
        store.assert_fact("ana", "mora_em", "Curitiba")
        connection = sqlite3.connect(self.db_path)
        self.addCleanup(connection.close)
        with self.assertRaises(sqlite3.DatabaseError):
            connection.execute(
                "UPDATE temporal_fact_events SET event_json = '{}' WHERE seq = 1"
            )
        connection.rollback()
        with self.assertRaises(sqlite3.DatabaseError):
            connection.execute("DELETE FROM temporal_fact_events WHERE seq = 1")
        connection.rollback()
        self.assertEqual(len(store.export_snapshot()["events"]), 1)

    def test_reopening_rejects_event_tampering(self):
        store = self.open_store()
        store.assert_fact("ana", "mora_em", "Curitiba")
        store.close()
        connection = sqlite3.connect(self.db_path)
        connection.execute("DROP TRIGGER temporal_fact_events_no_update")
        event_json = connection.execute(
            "SELECT event_json FROM temporal_fact_events WHERE seq = 1"
        ).fetchone()[0]
        event = json.loads(event_json)
        event["fact"]["object"] = "adulterado"
        connection.execute(
            "UPDATE temporal_fact_events SET event_json = ? WHERE seq = 1",
            (json.dumps(event, sort_keys=True, separators=(",", ":")),),
        )
        connection.commit()
        connection.close()

        with self.assertRaises(ValueError):
            self.open_store()

    def test_reopening_detects_tail_truncation_against_persisted_head(self):
        store = self.open_store()
        store.assert_fact("ana", "mora_em", "Curitiba")
        store.close()
        connection = sqlite3.connect(self.db_path)
        connection.execute("DROP TRIGGER temporal_fact_events_no_delete")
        connection.execute("DELETE FROM temporal_fact_events WHERE seq = 1")
        connection.commit()
        connection.close()

        with self.assertRaises(ValueError):
            self.open_store()

    def test_composite_close_and_assert_roll_back_as_one_database_transaction(self):
        store = self.open_store()
        original = store.assert_fact("ana", "mora_em", "Curitiba", valid_from=0)
        before = store.export_snapshot()
        connection = sqlite3.connect(self.db_path)
        connection.execute(
            "CREATE TRIGGER reject_assert BEFORE INSERT ON temporal_fact_events "
            "WHEN NEW.kind = 'assert' BEGIN SELECT RAISE(ABORT, 'injected failure'); END"
        )
        connection.commit()
        connection.close()

        with self.assertRaises(sqlite3.IntegrityError):
            store.assert_fact("ana", "mora_em", "Lisboa", valid_from=200)
        self.assertEqual(store.export_snapshot(), before)
        self.assertEqual(store.history("ana", "mora_em")[0].valid_to, None)
        connection = sqlite3.connect(self.db_path)
        rows = connection.execute(
            "SELECT seq, content_hash FROM temporal_fact_events ORDER BY seq"
        ).fetchall()
        self.assertEqual(rows, [(1, before["events"][0]["hash"])])
        connection.execute("DROP TRIGGER reject_assert")
        connection.commit()
        connection.close()

        replacement = store.assert_fact("ana", "mora_em", "Lisboa", valid_from=200)
        self.assertEqual(replacement.fact_id, "tf-000002")
        self.assertEqual(store.history("ana", "mora_em")[0].superseded_by,
                         replacement.fact_id)
        self.assertEqual(original.fact_id, "tf-000001")

    def test_functional_predicates_must_match_the_persisted_configuration(self):
        store = self.open_store(functional=("mora_em",))
        store.assert_fact("ana", "mora_em", "Curitiba")
        store.close()
        with self.assertRaises(ValueError):
            self.open_store(functional=())

    def test_refresh_observes_events_written_by_another_store_instance(self):
        first = self.open_store()
        second = self.open_store()
        first.assert_fact("ana", "mora_em", "Curitiba")
        self.assertEqual(second.history("ana", "mora_em"), [])

        second.refresh()
        self.assertEqual([fact.object for fact in second.history("ana", "mora_em")],
                         ["Curitiba"])
        self.clock.value = 300.0
        second.assert_fact("ana", "mora_em", "Lisboa", valid_from=200)
        first.refresh()
        self.assertEqual([fact.object for fact in first.get_current_facts("ana")],
                         ["Lisboa"])
        self.assertEqual(first.head_hash, second.head_hash)

    def test_refresh_racing_with_close_raises_controlled_error(self):
        store = self.open_store()
        entered = threading.Event()
        proceed = threading.Event()
        errors = []
        original_lock = store._lock

        class GateLock:
            def __enter__(self):
                if threading.current_thread().name == "blocked-refresh":
                    entered.set()
                    if not proceed.wait(timeout=5):
                        raise TimeoutError("refresh não liberado")
                original_lock.acquire()
                return self

            def __exit__(self, *_):
                original_lock.release()

        store._lock = GateLock()

        def refresh():
            try:
                store.refresh()
            except Exception as exc:
                errors.append(exc)

        worker = threading.Thread(target=refresh, name="blocked-refresh")
        worker.start()
        try:
            self.assertTrue(entered.wait(timeout=5))
            store.close()
        finally:
            proceed.set()
            worker.join(timeout=5)

        self.assertFalse(worker.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], sqlite3.ProgrammingError)

    def test_independent_connections_serialize_writes_into_one_valid_chain(self):
        stores = [self.open_store(functional=()) for _ in range(4)]
        barrier = threading.Barrier(len(stores))
        errors = []

        def writer(index, store):
            try:
                barrier.wait(timeout=5)
                for number in range(8):
                    store.assert_fact(f"subject-{index}", "observes", str(number))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(index, store))
                   for index, store in enumerate(stores)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=20)

        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(errors, [])
        stores[0].refresh()
        snapshot = stores[0].export_snapshot()
        self.assertEqual(len(snapshot["events"]), 32)
        self.assertEqual([event["seq"] for event in snapshot["events"]],
                         list(range(1, 33)))
        self.assertEqual(stores[0].check_invariants(), [])
        self.assertEqual(len(stores[0].history("subject-0", "observes")), 8)


if __name__ == "__main__":
    unittest.main()
