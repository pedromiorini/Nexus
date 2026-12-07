"""Contrato: export_recovery_diagnostics(as_json) só aceita bool exato.

Na base 3cedae46 o retorno segue a verdade do Python. 1, "false", NaN e
infinito serializam; 0, "" e None devolvem o dict. True, False e o default
permanecem. limit e window_seconds já eram validados na análise; o flag não.

Hipóteses:
- H1: não-bool já levantava TypeError. Falsifica se a chamada devolve.
- H2: não-bool verdadeiro significa JSON. Não adotada: "false" é verdadeira.
- H3: não-bool falso significa dict. Falsifica se 0, None ou "" mudam o formato.
- H4: True, False, o default e o JSON compacto já medido preservam o caminho.
  Sobrevive se esses controles passam antes e depois.
- H5: checar o flag depois de montar o payload bastaria. Falsifica se
  as_json inválido com limit ou janela inválidos levanta o erro desses
  argumentos em vez de "as_json deve ser bool".
"""
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
from hypothesis import given, settings, strategies as st

from vita.nexus_constitutional_bridge_v3 import NexusConstitutionalBridge


class _Truthy:
    def __bool__(self):
        return True


class _Falsy:
    def __bool__(self):
        return False


class _Int(int):
    pass


_FROZEN = 1_700_000_000.0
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


def _open():
    bridge = NexusConstitutionalBridge(":memory:")
    bridge.record_policy_transition("active", "paused", "pausa", {"mode": "safe"})
    return bridge


def _export(bridge, *args, **kwargs):
    with patch("vita.nexus_constitutional_bridge_v3.time.time", return_value=_FROZEN):
        return bridge.export_recovery_diagnostics(*args, **kwargs)


class RecoveryDiagnosticsFlagContractTests(unittest.TestCase):
    def test_exact_bool_preserves_dict_and_json(self):
        bridge = _open()
        try:
            as_dict = _export(bridge, as_json=False)
            default = _export(bridge)
            encoded = _export(bridge, as_json=True)
            positional_dict = _export(bridge, 128, None, False)
            positional_json = _export(bridge, 128, None, True)

            self.assertEqual(default, as_dict)
            self.assertEqual(positional_dict, as_dict)
            self.assertIsInstance(as_dict, dict)
            self.assertIsInstance(encoded, str)
            self.assertIsInstance(positional_json, str)
            self.assertEqual(encoded, positional_json)
            self.assertEqual(
                encoded,
                json.dumps(as_dict, sort_keys=True, separators=(",", ":"), allow_nan=False),
            )
            self.assertEqual(as_dict["schema"], "nexus.recovery.diagnostics.v1")
            self.assertEqual(as_dict["generated_at"], _FROZEN)
            self.assertEqual(as_dict["events"][0]["payload"]["reason"], "pausa")
            result = bridge.validate_recovery_diagnostics(encoded)
            self.assertTrue(result["valid"])
            self.assertTrue(result["compatible"])
            self.assertEqual(result["errors"], [])
        finally:
            bridge.close()

    def test_exact_bool_still_validates_limit_and_window(self):
        bridge = _open()
        try:
            before = len(bridge.get_policy_audit())
            for flag in (True, False):
                with self.subTest(flag=flag):
                    with self.assertRaisesRegex(TypeError, "limit deve ser inteiro"):
                        bridge.export_recovery_diagnostics(limit=True, as_json=flag)
                    with self.assertRaisesRegex(ValueError, "window_seconds deve ser positivo e finito"):
                        bridge.export_recovery_diagnostics(window_seconds=float("nan"), as_json=flag)
                    with self.assertRaisesRegex(ValueError, "window_seconds deve ser positivo e finito"):
                        bridge.export_recovery_diagnostics(window_seconds=float("inf"), as_json=flag)
                    with self.assertRaisesRegex(ValueError, "window_seconds deve ser positivo e finito"):
                        bridge.export_recovery_diagnostics(window_seconds=-1, as_json=flag)
            self.assertEqual(len(bridge.get_policy_audit()), before)
            self.assertIsInstance(_export(bridge, as_json=True), str)
        finally:
            bridge.close()

    def test_non_bool_as_json_does_not_serialize(self):
        for flag in _INVALID_FLAGS:
            bridge = _open()
            try:
                before = _export(bridge)
                count = len(bridge.get_policy_audit())
                with self.subTest(flag=flag):
                    with self.assertRaisesRegex(TypeError, "as_json deve ser bool"):
                        bridge.export_recovery_diagnostics(as_json=flag)
                    self.assertEqual(_export(bridge), before)
                    self.assertEqual(len(bridge.get_policy_audit()), count)
                    self.assertIsInstance(_export(bridge, as_json=True), str)
            finally:
                bridge.close()

    def test_non_bool_is_rejected_before_limit_and_window(self):
        cases = (
            {"limit": True, "as_json": 1},
            {"window_seconds": float("nan"), "as_json": "false"},
            {"window_seconds": float("-inf"), "as_json": 0},
            {"limit": True, "window_seconds": -1.0, "as_json": np.True_},
        )
        for kwargs in cases:
            bridge = _open()
            try:
                before = _export(bridge)
                count = len(bridge.get_policy_audit())
                with self.subTest(**{key: repr(value) for key, value in kwargs.items()}):
                    with self.assertRaisesRegex(TypeError, "as_json deve ser bool"):
                        bridge.export_recovery_diagnostics(**kwargs)
                    self.assertEqual(_export(bridge), before)
                    self.assertEqual(len(bridge.get_policy_audit()), count)
            finally:
                bridge.close()

    def test_positional_non_bool_is_rejected(self):
        bridge = _open()
        try:
            before = _export(bridge)
            with self.assertRaisesRegex(TypeError, "as_json deve ser bool"):
                bridge.export_recovery_diagnostics(128, None, "false")
            self.assertEqual(_export(bridge), before)
            self.assertIsInstance(_export(bridge, 128, None, True), str)
        finally:
            bridge.close()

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
        )
    )
    def test_generated_non_bool_flags_leave_the_snapshot_unchanged(self, flag):
        bridge = _open()
        try:
            before = _export(bridge)
            count = len(bridge.get_policy_audit())
            with self.assertRaisesRegex(TypeError, "as_json deve ser bool"):
                bridge.export_recovery_diagnostics(as_json=flag)
            self.assertEqual(_export(bridge), before)
            self.assertEqual(len(bridge.get_policy_audit()), count)
        finally:
            bridge.close()


if __name__ == "__main__":
    unittest.main()
