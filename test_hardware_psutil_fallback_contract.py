"""Contrato: fallback gracioso sem psutil no monitoramento de hardware.

Critérios pré-registrados (congelados antes do GREEN):

- C1: Com psutil ausente (sys.modules['psutil'] = None ou bloqueio de import),
  monitor_hardware, optimize_performance, create_shadow_clone e
  get_homeostasis_status devolvem resultado sem levantar exceção.
- C2: O retorno sem psutil marca indisponibilidade de forma explícita
  (available=False no snapshot ou no dict; create_shadow_clone devolve None
  e o snapshot corrente fica com available=False).
- C3: optimize_performance sem psutil não chama allocate_resources_dynamically
  com valor inválido.
- N1: Com dublê que imita psutil, comportamento e tipos de retorno atuais
  não mudam.
- N2: allocate_resources_dynamically com snapshot válido mantém o resultado
  atual (ocioso e saturado).
- N3: este arquivo é o único test_*.py novo; testes existentes não são o
  objeto deste contrato.

Hipóteses:
- H1: os quatro métodos já devolvem resultado sem psutil. Falsifica se
  qualquer um levanta.
- H2: o retorno sem psutil já marca available=False. Falsifica se o campo
  falta ou é outro valor.
- H3: optimize_performance sem psutil já evita allocate com snapshot
  inválido. Falsifica se allocate recebe None, bool, NaN, inf ou não-número.
- H4: com dublê de psutil, tipos e campos medidos permanecem. Falsifica se
  o tipo muda ou um campo medido diverge.
"""
from __future__ import annotations

import math
import sys
import types
import unittest
from typing import Any, Callable, Dict
from unittest.mock import patch

from core.constitutional_brain import (
    HardwareSnapshot,
    RealHardwareAwareSelfOptimization,
    ResourceAllocation,
    ShadowClone,
)


_MISSING = object()


class _FakeVirtualMemory:
    percent = 33.0
    available = 4096 * 1024 * 1024


def _fake_psutil() -> types.ModuleType:
    module = types.ModuleType("psutil")
    module.cpu_percent = lambda interval=0.1: 12.5  # type: ignore[attr-defined]
    module.virtual_memory = lambda: _FakeVirtualMemory()  # type: ignore[attr-defined]
    return module


class _PsutilGuard:
    """Restore sys.modules['psutil'] after a simulated absence or double."""

    def __init__(self) -> None:
        self._previous: Any = _MISSING

    def set(self, value: Any) -> None:
        if self._previous is _MISSING:
            self._previous = sys.modules["psutil"] if "psutil" in sys.modules else _MISSING
        if value is _MISSING:
            sys.modules.pop("psutil", None)
        else:
            sys.modules["psutil"] = value

    def restore(self) -> None:
        if self._previous is _MISSING:
            sys.modules.pop("psutil", None)
        else:
            sys.modules["psutil"] = self._previous
        self._previous = _MISSING


def _optimizer() -> RealHardwareAwareSelfOptimization:
    return RealHardwareAwareSelfOptimization()


def _finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _snapshot_is_valid_for_allocate(snapshot: Any) -> bool:
    if not isinstance(snapshot, HardwareSnapshot):
        return False
    fields = (
        snapshot.cpu_percent,
        snapshot.ram_percent,
        snapshot.ram_available_mb,
        snapshot.gpu_percent,
        snapshot.latency_ms,
    )
    return all(_finite_number(field) for field in fields)


def _unavailable_marked(result: Any, optimizer: RealHardwareAwareSelfOptimization) -> bool:
    if result is None:
        snapshot = optimizer.current_snapshot
        return snapshot is not None and getattr(snapshot, "available", None) is False
    if isinstance(result, dict):
        return result.get("available") is False
    return getattr(result, "available", None) is False


class HardwarePsutilFallbackContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self._guard = _PsutilGuard()

    def tearDown(self) -> None:
        self._guard.restore()

    def _block_psutil_none(self) -> None:
        self._guard.set(None)

    def _block_psutil_missing(self) -> None:
        self._guard.set(_MISSING)

        real_import = __import__

        def _blocked(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "psutil" or name.startswith("psutil."):
                raise ImportError("simulated missing psutil")
            return real_import(name, *args, **kwargs)

        self._import_patch = patch("builtins.__import__", side_effect=_blocked)
        self._import_patch.start()
        self.addCleanup(self._import_patch.stop)

    def _install_fake_psutil(self) -> None:
        self._guard.set(_fake_psutil())

    def _call_four(
        self, optimizer: RealHardwareAwareSelfOptimization
    ) -> Dict[str, Any]:
        results: Dict[str, Any] = {}
        for name in (
            "monitor_hardware",
            "optimize_performance",
            "create_shadow_clone",
            "get_homeostasis_status",
        ):
            method: Callable[[], Any] = getattr(optimizer, name)
            results[name] = method()
        return results

    def test_c1_methods_return_without_raising_when_psutil_is_none(self) -> None:
        self._block_psutil_none()
        optimizer = _optimizer()
        results = self._call_four(optimizer)
        self.assertIsInstance(results["monitor_hardware"], HardwareSnapshot)
        self.assertIsInstance(results["optimize_performance"], dict)
        clone = results["create_shadow_clone"]
        self.assertTrue(clone is None or isinstance(clone, ShadowClone))
        self.assertIsInstance(results["get_homeostasis_status"], dict)

    def test_c1_methods_return_without_raising_when_import_is_blocked(self) -> None:
        self._block_psutil_missing()
        optimizer = _optimizer()
        results = self._call_four(optimizer)
        self.assertIsInstance(results["monitor_hardware"], HardwareSnapshot)
        self.assertIsInstance(results["optimize_performance"], dict)
        clone = results["create_shadow_clone"]
        self.assertTrue(clone is None or isinstance(clone, ShadowClone))
        self.assertIsInstance(results["get_homeostasis_status"], dict)

    def test_c2_unavailable_is_explicit_when_psutil_is_none(self) -> None:
        self._block_psutil_none()
        optimizer = _optimizer()
        results = self._call_four(optimizer)
        for name, result in results.items():
            with self.subTest(method=name):
                self.assertTrue(
                    _unavailable_marked(result, optimizer),
                    f"{name} returned {result!r} without available=False",
                )
        snapshot = results["monitor_hardware"]
        self.assertIs(snapshot.available, False)
        self.assertIs(results["optimize_performance"].get("available"), False)
        self.assertIs(results["get_homeostasis_status"].get("available"), False)
        self.assertIsNone(results["create_shadow_clone"])
        self.assertIsNotNone(optimizer.current_snapshot)
        self.assertIs(optimizer.current_snapshot.available, False)

    def test_c3_optimize_without_psutil_does_not_allocate_invalid_snapshot(self) -> None:
        self._block_psutil_none()
        optimizer = _optimizer()
        seen: list[Any] = []
        original = optimizer.allocate_resources_dynamically

        def _spy(snapshot: HardwareSnapshot) -> ResourceAllocation:
            seen.append(snapshot)
            self.assertTrue(
                _snapshot_is_valid_for_allocate(snapshot),
                f"allocate received invalid snapshot: {snapshot!r}",
            )
            return original(snapshot)

        optimizer.allocate_resources_dynamically = _spy  # type: ignore[method-assign]
        result = optimizer.optimize_performance()
        self.assertIsInstance(result, dict)
        for snapshot in seen:
            self.assertTrue(_snapshot_is_valid_for_allocate(snapshot))

    def test_n1_fake_psutil_keeps_current_return_types_and_fields(self) -> None:
        self._install_fake_psutil()
        optimizer = _optimizer()
        snapshot = optimizer.monitor_hardware()
        self.assertIsInstance(snapshot, HardwareSnapshot)
        self.assertEqual(snapshot.cpu_percent, 12.5)
        self.assertEqual(snapshot.ram_percent, 33.0)
        self.assertEqual(snapshot.ram_available_mb, 4096.0)
        self.assertIsInstance(snapshot.gpu_percent, float)
        self.assertIsInstance(snapshot.latency_ms, float)
        self.assertTrue(
            snapshot.bottleneck_detected is None
            or isinstance(snapshot.bottleneck_detected, str)
        )

        gains = optimizer.optimize_performance()
        self.assertIsInstance(gains, dict)
        self.assertEqual(
            set(gains),
            {"cpu_utilization", "ram_efficiency", "latency_reduction"},
        )
        for value in gains.values():
            self.assertIsInstance(value, float)
            self.assertTrue(math.isfinite(value))

        clone = optimizer.create_shadow_clone()
        self.assertTrue(clone is None or isinstance(clone, ShadowClone))

        status = optimizer.get_homeostasis_status()
        self.assertIsInstance(status, dict)
        self.assertEqual(
            set(status),
            {
                "in_homeostasis",
                "cpu_status",
                "ram_status",
                "latency_status",
                "bottleneck",
                "active_clones",
            },
        )
        self.assertIsInstance(status["in_homeostasis"], bool)
        self.assertIsInstance(status["cpu_status"], str)
        self.assertIsInstance(status["ram_status"], str)
        self.assertIsInstance(status["latency_status"], str)
        self.assertIsInstance(status["active_clones"], int)
        self.assertNotIsInstance(status["active_clones"], bool)

    def test_n2_allocate_with_valid_idle_snapshot_keeps_current_result(self) -> None:
        optimizer = _optimizer()
        snapshot = HardwareSnapshot(
            timestamp=1.0,
            cpu_percent=20.0,
            ram_percent=40.0,
            ram_available_mb=3000.0,
            gpu_percent=0.0,
            latency_ms=1.0,
            bottleneck_detected=None,
        )
        allocation = optimizer.allocate_resources_dynamically(snapshot)
        self.assertEqual(
            allocation,
            ResourceAllocation(
                swarm_agents=6,
                mcts_depth=5,
                memory_cache_size=1100,
                attention_budget=1.0,
                parallel_threads=3,
            ),
        )

    def test_n2_allocate_with_valid_busy_snapshot_keeps_current_result(self) -> None:
        optimizer = _optimizer()
        snapshot = HardwareSnapshot(
            timestamp=1.0,
            cpu_percent=90.0,
            ram_percent=80.0,
            ram_available_mb=100.0,
            gpu_percent=0.0,
            latency_ms=150.0,
            bottleneck_detected="cpu",
        )
        allocation = optimizer.allocate_resources_dynamically(snapshot)
        self.assertEqual(
            allocation,
            ResourceAllocation(
                swarm_agents=4,
                mcts_depth=3,
                memory_cache_size=900,
                attention_budget=0.9,
                parallel_threads=1,
            ),
        )


if __name__ == "__main__":
    unittest.main()
