"""Contrato: TemporalFactStore.export_snapshot(as_json) só aceita bool exato.

Na base a190f97 o retorno segue a verdade do Python. 1, "false", NaN e
infinito serializam; 0, "" e None devolvem o dict. True, False e o default
permanecem.

Hipóteses:
- H1: não-bool já levantava TypeError. Falsifica se a chamada devolve.
- H2: não-bool verdadeiro significa JSON. Não adotada: "false" é verdadeira.
- H3: não-bool falso significa dict. Falsifica se 0, None ou "" mudam o formato.
- H4: True, False, o default e o JSON já medido preservam o caminho atual.
  Sobrevive se esses controles passam antes e depois.
- H5: checar o flag depois de copiar o log bastaria. Descartada: a decisão
  já escolhia string ou dict antes de qualquer falha de tipo.
"""
import json
import math
import unittest

from hypothesis import given, settings, strategies as st

from core.temporal_facts import TemporalFactStore


class _Truthy:
    def __bool__(self):
        return True


class _Falsy:
    def __bool__(self):
        return False


class _Int(int):
    pass


class _Clock:
    def __call__(self):
        return 100.0


def _store():
    store = TemporalFactStore(functional_predicates=("mora_em",), clock=_Clock())
    store.assert_fact("ana", "mora_em", "Curitiba", source="user")
    return store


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


class TemporalSnapshotFlagContractTests(unittest.TestCase):
    def test_exact_bool_preserves_dict_and_json(self):
        store = _store()
        as_dict = store.export_snapshot(as_json=False)
        default = store.export_snapshot()
        encoded = store.export_snapshot(as_json=True)
        positional_dict = store.export_snapshot(False)
        positional_json = store.export_snapshot(True)

        self.assertEqual(default, as_dict)
        self.assertEqual(positional_dict, as_dict)
        self.assertIsInstance(as_dict, dict)
        self.assertIsInstance(encoded, str)
        self.assertIsInstance(positional_json, str)
        self.assertEqual(encoded, positional_json)
        self.assertEqual(
            encoded,
            json.dumps(as_dict, sort_keys=True, allow_nan=False),
        )
        self.assertEqual(as_dict["schema"], "nexus.temporal_facts.v1")
        self.assertEqual(as_dict["events"][0]["fact"]["object"], "Curitiba")

        restored = TemporalFactStore.from_snapshot(encoded, clock=_Clock())
        self.assertEqual(restored.export_snapshot(), as_dict)
        self.assertEqual(restored.head_hash, store.head_hash)

    def test_non_bool_as_json_does_not_serialize(self):
        for flag in _INVALID_FLAGS:
            store = _store()
            before = store.export_snapshot()
            head = store.head_hash
            with self.subTest(flag=flag):
                with self.assertRaisesRegex(TypeError, "as_json deve ser bool"):
                    store.export_snapshot(as_json=flag)
                self.assertEqual(store.export_snapshot(), before)
                self.assertEqual(store.head_hash, head)
                self.assertIsInstance(store.export_snapshot(as_json=True), str)

    def test_positional_non_bool_is_rejected(self):
        store = _store()
        before = store.export_snapshot()
        with self.assertRaisesRegex(TypeError, "as_json deve ser bool"):
            store.export_snapshot("false")
        self.assertEqual(store.export_snapshot(), before)
        self.assertIsInstance(store.export_snapshot(True), str)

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
    def test_generated_non_bool_flags_leave_the_snapshot_unchanged(self, flag):
        store = _store()
        before = store.export_snapshot()
        head = store.head_hash
        with self.assertRaisesRegex(TypeError, "as_json deve ser bool"):
            store.export_snapshot(as_json=flag)
        self.assertEqual(store.export_snapshot(), before)
        self.assertEqual(store.head_hash, head)


if __name__ == "__main__":
    unittest.main()
