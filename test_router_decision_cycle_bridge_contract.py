"""C1–C3 da ponte. O C1 passou a exigir uma chamada pelo atributo do módulo:
a seção B liga o ciclo. O resultado de route("ping", {}) continua um dict com success.

Critérios em docs/cognitivo/PONTE_CENTRALROUTER_CARACTERIZACAO_2026-11-10.md.
"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from core.cognitivo import decision_cycle
from core.constitutional_brain import (
    CentralRouter,
    CompleteNexusBrain,
    EthicsGuard,
    ModuleType,
)
from test_router_fail_closed_contract import _budget_capabilities

MODULE_NAMES = frozenset({
    "BUDGET",
    "CAUSAL",
    "EPISODIC",
    "INCREMENTAL_LEARNER",
    "JAILBREAK",
    "KNOWLEDGE_GRAPH",
    "LOG",
    "MCTS_PLANNER",
    "MEMORY",
    "REASONING",
    "SWARM",
    "WORLD_MODEL",
})

ZERO_STATISTICS = {
    "total_events_tracked": 0,
    "total_relations_detected": 0,
    "total_sequences_built": 0,
    "avg_sequence_length": 0.0,
    "active_events": 0,
    "temporal_relations": 0,
}


class RouterCallsDecisionCycleAfterBudgetReservation(unittest.TestCase):
    def test_route_ping_with_budget_only_invokes_the_cycle_once(self):
        calls = []
        log = SimpleNamespace(log_event=lambda *args, **kwargs: "hash")
        jailbreak = SimpleNamespace(detect=lambda prompt: SimpleNamespace(detected=False))
        guard = EthicsGuard(log, jailbreak)
        budget = _budget_capabilities(SimpleNamespace(reserve_budget=lambda *args, **kwargs: True))
        router = CentralRouter({ModuleType.BUDGET: budget}, guard)
        real = decision_cycle.run_decision_cycle

        def spy(*args, **kwargs):
            calls.append((args, kwargs))
            return real(*args, **kwargs)

        with patch("core.cognitivo.decision_cycle.run_decision_cycle", spy):
            result = router.route("ping", {})
        self.assertIsInstance(result, dict)
        self.assertIn("success", result)
        self.assertEqual(len(calls), 1)


class TemporalReasoningStaysUntrackedAfterConstruction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.brain = CompleteNexusBrain()

    def test_statistics_start_at_zero_and_no_event_is_tracked(self):
        engine = self.brain.temporal_reasoning
        self.assertEqual(engine.get_statistics(), ZERO_STATISTICS)
        self.assertEqual(engine.events, [])

    def test_integration_map_keeps_temporal_none_and_module_type_is_unchanged(self):
        temporal = self.brain.integration_orchestration.all_modules["temporal"]
        self.assertIsNone(temporal)
        self.assertEqual(frozenset(member.name for member in ModuleType), MODULE_NAMES)
