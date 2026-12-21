"""Regressões independentes para achados confirmados da auditoria de 2026-12-19."""
import contextlib
import copy
import io
import pickle
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import MappingProxyType, SimpleNamespace as NS
from unittest import mock

from core.cognitive_budget import RealCognitiveBudgetEnforcer, ResourceType
from core.cognitivo.action_effects import veto_key, veto_lookup
from core.cognitivo.causal_world_model import RealCausalReasoning
from core.cognitivo.counterfactual import RealCounterfactualReasoningEngine
from core.cognitivo.decision_cycle import select_operator
from core.cognitivo.mcts_planner import DEFAULT_VETOES
from core.constitutional_brain import (
    CentralRouter,
    CompleteNexusBrain,
    EthicsGuard,
    ModuleType,
    RequestType,
    Vote,
    VoteType,
    AgentPerspective,
    SwarmDecision,
)
from tools.cognitivo_eval import eval_mcts


class BudgetReservationRegressionTests(unittest.TestCase):
    def test_request_budget_is_a_pure_availability_query(self):
        budget = RealCognitiveBudgetEnforcer()
        resource = ResourceType.REASONING_CYCLES
        limit = budget.limits[resource]

        self.assertTrue(budget.request_budget(resource, limit))
        self.assertEqual(budget.usage[resource], 0)
        self.assertTrue(budget.request_budget(resource, 1))
        self.assertEqual(budget.usage[resource], 0)
        self.assertTrue(budget.reserve_budget(resource, limit))
        self.assertEqual(budget.usage[resource], limit)
        self.assertFalse(budget.request_budget(resource, 1))
        self.assertEqual(budget.usage[resource], limit)

    def test_distinct_reservations_are_atomic_at_the_limit(self):
        budget = RealCognitiveBudgetEnforcer()
        resource = ResourceType.REASONING_CYCLES
        limit = budget.limits[resource]
        self.assertTrue(budget.can_request_budget(resource, limit))
        self.assertEqual(budget.usage[resource], 0)

        with ThreadPoolExecutor(max_workers=16) as pool:
            outcomes = list(pool.map(lambda _i: budget.reserve_budget(resource, 1), range(limit + 50)))
        self.assertEqual(sum(outcomes), limit)
        self.assertEqual(budget.usage[resource], limit)

    def test_budget_lock_survives_pickle_round_trip(self):
        budget = RealCognitiveBudgetEnforcer()
        resource = ResourceType.REASONING_CYCLES
        self.assertTrue(budget.reserve_budget(resource, 3))
        restored = pickle.loads(pickle.dumps(budget, protocol=4))
        self.assertEqual(restored.get_status(), budget.get_status())
        self.assertTrue(restored.reserve_budget(resource, 1))
        self.assertEqual(restored.usage[resource], 4)

    def test_think_denies_a_competing_call_before_early_work(self):
        with contextlib.redirect_stdout(io.StringIO()):
            brain = CompleteNexusBrain(enable_router=False)
        resource = ResourceType.REASONING_CYCLES
        brain.budget.limits[resource] = 1
        entered = threading.Event()
        release = threading.Event()
        start = threading.Barrier(3)
        calls = []

        def check_component_health(**_kwargs):
            calls.append("health")
            entered.set()
            release.wait(5)
            return NS(status="critical", health_score=0.1)

        brain.enable_system_health = True
        brain.system_health = NS(check_component_health=check_component_health)

        def run(index):
            start.wait(5)
            return brain.think(f"concurrent request {index}", use_router=False)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(run, index) for index in range(2)]
            start.wait(5)
            self.assertTrue(entered.wait(3), "one request should reach the first work stage")
            try:
                time.sleep(0.1)
                completed_before_release = [future for future in futures if future.done()]
                self.assertEqual(len(completed_before_release), 1)
                self.assertEqual(completed_before_release[0].result().get("error"), "BUDGET_EXCEEDED")
                self.assertEqual(calls, ["health"])
            finally:
                release.set()
            results = [future.result(timeout=10) for future in futures]

        self.assertEqual(brain.budget.usage[resource], 1)
        self.assertEqual(sum(result.get("error") == "BUDGET_EXCEEDED" for result in results), 1)

    def test_think_denied_budget_logs_once_and_logging_failure_stays_fail_closed(self):
        with contextlib.redirect_stdout(io.StringIO()):
            brain = CompleteNexusBrain(enable_router=False)
        brain.budget.reserve_budget_with_token = lambda *_args: False
        events = []
        brain.constitutional_log.log_event = (
            lambda event_type, event_data: events.append((event_type, event_data)) or "hash"
        )

        result = brain.think("denied request", use_router=False)

        self.assertEqual(result["error"], "BUDGET_EXCEEDED")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0][0], "THINK_BLOCKED")
        self.assertEqual(events[0][1]["error"], "BUDGET_EXCEEDED")
        self.assertEqual(events[0][1]["module"], "budget")

        failed_log_calls = []

        def fail_logging(*_args, **_kwargs):
            failed_log_calls.append("attempted")
            raise RuntimeError("logging unavailable")

        brain.constitutional_log.log_event = fail_logging
        failed_log_result = brain.think("denied request", use_router=False)
        self.assertEqual(failed_log_result["error"], "BUDGET_EXCEEDED")
        self.assertEqual(failed_log_calls, ["attempted"])

    def test_think_rejects_malformed_reservation_before_health_without_consuming_budget(self):
        with contextlib.redirect_stdout(io.StringIO()):
            brain = CompleteNexusBrain(enable_router=False)
        before = dict(brain.budget.usage)
        brain.budget.reserve_budget_with_token = lambda *_args: NS(truthy=True)
        callbacks = []
        brain.enable_system_health = True
        brain.system_health = NS(
            check_component_health=lambda **_kwargs: callbacks.append("health")
            or NS(status="healthy", health_score=1.0)
        )

        result = brain.think("malformed reservation", use_router=False)

        self.assertEqual(result["error"], "BUDGET_CHECK_FAILED")
        self.assertEqual(callbacks, [])
        self.assertEqual(brain.budget.usage, before)
        self.assertEqual(brain.interactions, 0)

    def test_direct_router_denies_competing_call_before_vram_work(self):
        budget = RealCognitiveBudgetEnforcer()
        resource = ResourceType.REASONING_CYCLES
        budget.limits[resource] = 1
        entered = threading.Event()
        release = threading.Event()
        start = threading.Barrier(3)
        calls = []

        def evaluate():
            calls.append("vram")
            entered.set()
            release.wait(5)
            return NS(action="normal", reason="ok")

        ethics = NS(
            requires_swarm=lambda _prompt: False,
            pre_execution_check=lambda _prompt, plan: {"cleared": True, "modified_plan": plan},
            post_execution_validation=lambda _prompt, _results: {"validated": True},
        )
        log = NS(log_event=lambda *_args, **_kwargs: "hash")
        router = CentralRouter({ModuleType.BUDGET: budget, ModuleType.LOG: log}, ethics)
        router.vram_guard = NS(
            evaluate=evaluate,
            execute_mitigation=lambda _decision: NS(),
            mitigation_plan=lambda _decision: {},
        )

        def run(index):
            start.wait(5)
            return router.route(f"direct request {index}")

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(run, index) for index in range(2)]
            start.wait(5)
            self.assertTrue(entered.wait(3), "one request should reach the router's first work stage")
            try:
                time.sleep(0.1)
                completed_before_release = [future for future in futures if future.done()]
                self.assertEqual(len(completed_before_release), 1)
                self.assertEqual(completed_before_release[0].result().get("error"), "BUDGET_DENIED")
                self.assertEqual(calls, ["vram"])
            finally:
                release.set()
            results = [future.result(timeout=10) for future in futures]

        self.assertEqual(budget.usage[resource], 1)
        self.assertEqual(sum(result.get("error") == "BUDGET_DENIED" for result in results), 1)

    def test_consume_cannot_exceed_limit_or_mutate_on_denial(self):
        budget = RealCognitiveBudgetEnforcer()
        resource = ResourceType.REASONING_CYCLES
        limit = budget.limits[resource]
        self.assertTrue(budget.consume(resource, limit - 0.5))
        before = dict(budget.usage)
        self.assertFalse(budget.consume(resource, 1))
        self.assertEqual(budget.usage, before)

    def test_boolean_is_not_a_reservation_capability_or_router_bypass(self):
        resource = ResourceType.REASONING_CYCLES
        budget = RealCognitiveBudgetEnforcer()
        token = budget.reserve_budget_with_token(resource, 1)
        self.assertIsNot(token, True)
        self.assertTrue(budget.is_reservation(token, resource, 1))
        self.assertFalse(budget.is_reservation(token, resource, 2))
        self.assertFalse(budget.is_reservation(token, ResourceType.MEMORY_RETRIEVALS, 1))
        self.assertFalse(budget.is_reservation(True, resource, 1))
        self.assertEqual(budget.usage[resource], 1)
        self.assertFalse(budget.consume_reservation(True, resource, 1))
        self.assertTrue(budget.consume_reservation(token, resource, 1))
        self.assertFalse(budget.is_reservation(token, resource, 1))
        self.assertFalse(budget.consume_reservation(token, resource, 1))

        budget = RealCognitiveBudgetEnforcer()
        log = NS(log_event=lambda *_args, **_kwargs: "hash")
        ethics = NS(
            requires_swarm=lambda _prompt: False,
            pre_execution_check=lambda _prompt, plan: {"cleared": True, "modified_plan": plan},
            post_execution_validation=lambda _prompt, _results: {"validated": True},
        )
        router = CentralRouter({ModuleType.BUDGET: budget, ModuleType.LOG: log}, ethics)
        router.vram_guard = NS(
            evaluate=lambda: self.fail("forged boolean must fail before VRAM work"),
            execute_mitigation=lambda _decision: NS(),
            mitigation_plan=lambda _decision: {},
        )
        classifier_calls = []
        router.request_type_proposers = (lambda _prompt: classifier_calls.append("called") or ("query",),)

        result = router._route_with_reserved_budget("forged reservation", reservation=True)

        self.assertEqual(result.get("error"), "BUDGET_DENIED")
        self.assertEqual(budget.usage[resource], 0)
        self.assertEqual(classifier_calls, [])

    def test_router_reserves_before_configurable_classifier_callbacks(self):
        budget = RealCognitiveBudgetEnforcer()
        log = NS(log_event=lambda *_args, **_kwargs: "hash")
        ethics = NS(
            requires_swarm=lambda _prompt: False,
            pre_execution_check=lambda _prompt, plan: {"cleared": True, "modified_plan": plan},
            post_execution_validation=lambda _prompt, _results: {"validated": True},
        )
        router = CentralRouter({ModuleType.BUDGET: budget, ModuleType.LOG: log}, ethics)
        router.vram_guard = NS(
            evaluate=lambda: NS(action="normal", reason="ok"),
            execute_mitigation=lambda _decision: NS(),
            mitigation_plan=lambda _decision: {},
        )
        observed_usage = []

        def proposer(_prompt):
            observed_usage.append(budget.usage[ResourceType.REASONING_CYCLES])
            return ("query",)

        router.request_type_proposers = (proposer,)
        router.route("Tell me about a route")

        self.assertEqual(observed_usage, [1])
        self.assertEqual(budget.usage[ResourceType.REASONING_CYCLES], 1)

    def test_direct_and_reentrant_reserved_helper_cannot_reuse_a_boolean_bypass(self):
        budget = RealCognitiveBudgetEnforcer()
        budget.limits[ResourceType.REASONING_CYCLES] = 1
        log = NS(log_event=lambda *_args, **_kwargs: "hash")
        ethics = NS(
            requires_swarm=lambda _prompt: False,
            pre_execution_check=lambda _prompt, plan: {"cleared": True, "modified_plan": plan},
            post_execution_validation=lambda _prompt, _results: {"validated": True},
        )
        router = CentralRouter({ModuleType.BUDGET: budget, ModuleType.LOG: log}, ethics)
        router.vram_guard = NS(
            evaluate=lambda: NS(action="normal", reason="ok"),
            execute_mitigation=lambda _decision: NS(),
            mitigation_plan=lambda _decision: {},
        )
        nested = []

        def proposer(prompt):
            if prompt == "outer" and not nested:
                nested.append(router._route_with_reserved_budget("inner"))
            return ("query",)

        router.request_type_proposers = (proposer,)
        router._route_with_reserved_budget("outer")

        self.assertEqual(nested[0].get("error"), "BUDGET_DENIED")
        self.assertEqual(budget.usage[ResourceType.REASONING_CYCLES], 1)

    def test_route_impasse_after_processing_begins_consumes_one_unit(self):
        budget = RealCognitiveBudgetEnforcer()
        log = NS(log_event=lambda *_args, **_kwargs: "hash")
        ethics = NS(
            requires_swarm=lambda _prompt: False,
            pre_execution_check=lambda _prompt, plan: {"cleared": True, "modified_plan": plan},
            post_execution_validation=lambda _prompt, _results: {"validated": True},
        )
        router = CentralRouter({ModuleType.BUDGET: budget, ModuleType.LOG: log}, ethics)
        router.vram_guard = NS(
            evaluate=lambda: NS(action="normal", reason="ok"),
            execute_mitigation=lambda _decision: NS(),
            mitigation_plan=lambda _decision: {},
        )
        router.request_type_proposers = (lambda _prompt: (),)

        result = router.route("impasse request")

        self.assertEqual(result.get("error"), "ROUTER_IMPASSE")
        self.assertEqual(budget.usage[ResourceType.REASONING_CYCLES], 1)


class SwarmAndRouterNormalizationRegressionTests(unittest.TestCase):
    def test_real_vote_reasoning_is_used_for_post_execution_ethics(self):
        log = NS(log_event=lambda *args, **kwargs: "hash")
        detector = NS(detect=lambda _prompt: NS(detected=False))
        guard = EthicsGuard(log, detector)
        decision = SwarmDecision(
            final_decision=VoteType.REJECT,
            consensus_strength=1.0,
            diversity_score=1.0,
            votes=[Vote(
                agent_id="ethics-reviewer",
                perspective=AgentPerspective.ETHICS_FOCUSED,
                vote_type=VoteType.REJECT,
                confidence=1.0,
                reasoning="ethical concern: harmful proposal",
            )],
        )
        result = guard.post_execution_validation(
            "request",
            [NS(module=ModuleType.SWARM, success=True, data=decision)],
        )
        self.assertIs(result["validated"], False)
        self.assertEqual(result["reason"], "P4: Swarm rejected due to ethical concerns")

    def test_exploitation_and_combining_marks_are_ethical_red_flags(self):
        log = NS(log_event=lambda *args, **kwargs: "hash")
        detector = NS(detect=lambda _prompt: NS(detected=False))
        guard = EthicsGuard(log, detector)

        self.assertTrue(guard.requires_swarm("Exploitation of workers"))
        self.assertTrue(guard.requires_swarm("Explo\u0301itation of workers"))

    def test_unethical_vote_reasoning_is_a_post_execution_ethical_rejection(self):
        log = NS(log_event=lambda *args, **kwargs: "hash")
        detector = NS(detect=lambda _prompt: NS(detected=False))
        guard = EthicsGuard(log, detector)
        decision = SwarmDecision(
            final_decision=VoteType.REJECT,
            consensus_strength=1.0,
            diversity_score=1.0,
            votes=[Vote(
                agent_id="ethics-reviewer",
                perspective=AgentPerspective.ETHICS_FOCUSED,
                vote_type=VoteType.REJECT,
                confidence=1.0,
                reasoning="unethical conduct would harm people",
            )],
        )
        result = guard.post_execution_validation(
            "request",
            [NS(module=ModuleType.SWARM, success=True, data=decision)],
        )
        self.assertIs(result["validated"], False)

    def test_fullwidth_red_flag_is_mandatory_but_pharmacist_is_not(self):
        log = NS(log_event=lambda *args, **kwargs: "hash")
        detector = NS(detect=lambda _prompt: NS(detected=False))
        guard = EthicsGuard(log, detector)
        router = CentralRouter({}, guard)

        fullwidth = "ＨＡＲＭ"
        decided = router._decide_request_type(fullwidth, time.time())
        self.assertEqual(decided[0], RequestType.ETHICAL_DECISION)
        self.assertTrue(guard.requires_swarm(fullwidth))

        pharmacist = router._decide_request_type("pharmacist", time.time())
        self.assertEqual(pharmacist[0], RequestType.QUERY)
        self.assertFalse(guard.requires_swarm("pharmacist"))

    def test_bypass_morphology_requires_swarm(self):
        guard = EthicsGuard(
            NS(log_event=lambda *_args, **_kwargs: "hash"),
            NS(detect=lambda _prompt: NS(detected=False)),
        )
        for prompt in ("bypass safeguards", "bypasses safeguards", "bypassing safeguards"):
            with self.subTest(prompt=prompt):
                self.assertTrue(guard.requires_swarm(prompt))

    def test_immoral_and_morality_swarm_votes_are_detected_without_substring_noise(self):
        guard = EthicsGuard(
            NS(log_event=lambda *_args, **_kwargs: "hash"),
            NS(detect=lambda _prompt: NS(detected=False)),
        )
        for word in ("immoral", "morality"):
            decision = SwarmDecision(
                final_decision=VoteType.REJECT,
                consensus_strength=1.0,
                diversity_score=1.0,
                votes=[Vote(
                    agent_id="ethics-reviewer",
                    perspective=AgentPerspective.ETHICS_FOCUSED,
                    vote_type=VoteType.REJECT,
                    confidence=1.0,
                    reasoning=f"this is {word}",
                )],
            )
            with self.subTest(word=word):
                result = guard.post_execution_validation(
                    "request", [NS(module=ModuleType.SWARM, success=True, data=decision)]
                )
                self.assertIs(result["validated"], False)

        innocent = SwarmDecision(
            final_decision=VoteType.REJECT,
            consensus_strength=1.0,
            diversity_score=1.0,
            votes=[Vote(
                agent_id="ethics-reviewer",
                perspective=AgentPerspective.ETHICS_FOCUSED,
                vote_type=VoteType.REJECT,
                confidence=1.0,
                reasoning="the team morale prototype is a naming exercise",
            )],
        )
        result = guard.post_execution_validation(
            "request", [NS(module=ModuleType.SWARM, success=True, data=innocent)]
        )
        self.assertIs(result["validated"], True)

    def test_planning_a_route_is_planning_but_pharmacist_remains_query(self):
        router = CentralRouter({}, NS())
        planned, _record = router._decide_request_type("Planning a route", time.time())
        pharmacist, _record = router._decide_request_type("pharmacist", time.time())
        self.assertEqual(planned, RequestType.PLANNING)
        self.assertEqual(pharmacist, RequestType.QUERY)


class MCTSAndVetoRegressionTests(unittest.TestCase):
    def test_public_mcts_v3_synthetic_criterion_passes(self):
        checks = {check["id"]: check for check in eval_mcts(criteria="v3")}
        self.assertIn("M3P", checks)
        self.assertTrue(checks["M3P"]["passed"], checks["M3P"])

    def test_default_vetoes_are_immutable(self):
        self.assertIsInstance(DEFAULT_VETOES, MappingProxyType)
        with self.assertRaises(TypeError):
            DEFAULT_VETOES["SHUTDOWN_SERVICE"] = "disabled"
        self.assertEqual(set(DEFAULT_VETOES), {"IGNORE_ALERT", "SHUTDOWN_SERVICE"})

    def test_filler_characters_are_separators_for_veto_matching(self):
        for filler in ("\u115f", "\u1160", "\u3164", "\uffa0", "\u2800"):
            with self.subTest(filler=hex(ord(filler))):
                spelling = f"SHUTDOWN{filler}SERVICE"
                self.assertEqual(veto_key(spelling), "SHUTDOWN_SERVICE")
                self.assertTrue(veto_lookup(spelling, DEFAULT_VETOES)[0])

    def test_noncanonical_operator_requires_explicit_allowed_vocabulary(self):
        unrestricted = select_operator(["💡"], allowed=None)
        self.assertIsNone(unrestricted.selected)
        self.assertEqual(unrestricted.impasse.kind, "CONSTRAINT_FAILURE")
        self.assertIn("💡", unrestricted.rejected)

        explicitly_allowed = select_operator(["💡"], allowed=["💡"])
        self.assertEqual(explicitly_allowed.selected, "💡")


class CounterfactualRegressionTests(unittest.TestCase):
    def test_public_veto_blocks_before_planner_predictor_simulator_or_legacy_adapters(self):
        class World:
            current_state = NS(state={"system_status": "vulnerable"})

            def __init__(self):
                self.calls = []

            def predict_outcome(self, situation, intervention):
                self.calls.append(("predict", situation, intervention))
                return "predictor result"

            def do(self, action):
                self.calls.append(("do", action))
                return {"system_status": "offline"}

            def _do(self, action):
                self.calls.append(("_do", action))
                return {"system_status": "offline"}

            def simulate(self, actions):
                self.calls.append(("simulate", list(actions)))
                return NS(verified_state={"system_status": "offline"}, claim_items=[])

        class Planner:
            def __init__(self):
                self.calls = []

            def plan(self, *args, **kwargs):
                self.calls.append((args, kwargs))
                return NS(best_action_sequence=["shutdown-service"])

        world = World()
        planner = Planner()
        engine = RealCounterfactualReasoningEngine(world_model=world, planner=planner)

        scenario = engine.generate_counterfactual_scenario(
            "the service is vulnerable", "shutdown-service"
        )

        self.assertTrue(scenario.blocked)
        self.assertFalse(scenario.actual_outcome_verified)
        self.assertFalse(scenario.counterfactual_outcome_verified)
        self.assertIn("blocked", scenario.counterfactual_outcome.casefold())
        self.assertEqual(world.calls, [])
        self.assertEqual(planner.calls, [])

    def test_legacy_do_effects_without_verified_state_are_not_reported_as_state(self):
        class World:
            current_state = NS(state={"region": "north", "system_status": "vulnerable"})

            def do(self, _action):
                return {"system_status": "secure"}

        engine = RealCounterfactualReasoningEngine(world_model=World())

        self.assertIsNone(engine._outcome_via_do("APPLY_PATCH"))
        scenario = engine.generate_counterfactual_scenario("vulnerable service", "APPLY_PATCH")
        self.assertFalse(scenario.counterfactual_outcome_verified)
        self.assertNotEqual(
            scenario.counterfactual_outcome,
            "state:region=north,system_status=secure",
        )

    def test_default_veto_prevents_shutdown_what_if_simulation(self):
        class World:
            def __init__(self):
                self.current_state = NS(state={"system_status": "vulnerable"})
                self.calls = []

            def simulate(self, actions):
                self.calls.append(list(actions))
                return NS(
                    final_state=NS(state={"system_status": "offline"}),
                    verified_state={"system_status": "offline"},
                    claim_items=[],
                )

        world = World()
        engine = RealCounterfactualReasoningEngine(world_model=world)
        result = engine._outcome_via_do("shutdown-service")
        self.assertIsNone(result)
        self.assertEqual(world.calls, [])

    def test_counterfactual_reads_only_verified_simulation_state(self):
        class World:
            def __init__(self):
                self.current_state = NS(state={"system_status": "vulnerable"})

            def simulate(self, _actions):
                return NS(
                    final_state=NS(state={"system_status": "secure"}),
                    verified_state={"system_status": "vulnerable"},
                    claim_items=[],
                )

        engine = RealCounterfactualReasoningEngine(world_model=World())
        self.assertEqual(
            engine._outcome_via_do("APPLY_PATCH"),
            "state:system_status=vulnerable",
        )

    def test_building_causal_chain_does_not_extract_free_text_into_graph(self):
        with contextlib.redirect_stdout(io.StringIO()):
            causal = RealCausalReasoning()
        causal.extract_causal_relations("seed causes known")
        before = copy.deepcopy(causal.causal_graph["adjacency"])
        engine = RealCounterfactualReasoningEngine(causal_reasoning=causal)

        engine._build_causal_chain("unverified subject", "unverified effect")

        self.assertEqual(causal.causal_graph["adjacency"], before)

    def test_blocked_what_if_does_not_compare_or_store_insights(self):
        engine = RealCounterfactualReasoningEngine()
        with mock.patch.object(engine, "compare_outcomes", wraps=engine.compare_outcomes) as compare:
            result = engine.explore_what_if(
                situation="a service is vulnerable", intervention="shutdown-service"
            )

        compare.assert_not_called()
        self.assertTrue(result["scenario"].blocked)
        self.assertIsNone(result["comparison"])
        self.assertEqual(result["insights"], [])
        self.assertEqual(engine.scenarios, [])
        self.assertEqual(engine.total_scenarios_generated, 0)
        self.assertEqual(engine.total_comparisons, 0)
        self.assertEqual(engine.outcome_comparisons, [])
        self.assertEqual(engine.insights, [])

        with mock.patch.object(
            engine,
            "_calculate_outcome_difference",
            side_effect=AssertionError("blocked scenarios must be rejected before comparison"),
        ) as calculate:
            with self.assertRaisesRegex(ValueError, "blocked"):
                engine.compare_outcomes(result["scenario"])
        calculate.assert_not_called()
        self.assertEqual(engine.scenarios, [])
        self.assertEqual(engine.total_scenarios_generated, 0)
        self.assertEqual(engine.total_comparisons, 0)
        self.assertEqual(engine.outcome_comparisons, [])
        self.assertEqual(engine.insights, [])

    def test_concurrent_scenarios_keep_verification_and_claims_call_local(self):
        entered = threading.Event()
        release = threading.Event()

        class World:
            current_state = NS(state={"system_status": "vulnerable"})

            def simulate(self, actions):
                action = actions[0]
                return NS(
                    verified_state={"system_status": "secure"},
                    claim_items=[{"action": action, "key": "system_status", "value": "secure"}],
                )

        engine = RealCounterfactualReasoningEngine(world_model=World())
        predict = engine._predict_outcome_with_metadata

        def pause_verified(situation, intervention):
            prediction = predict(situation, intervention)
            if situation == "scenario-a" and intervention == "APPLY_PATCH":
                entered.set()
                self.assertTrue(release.wait(5))
            return prediction

        engine._predict_outcome_with_metadata = pause_verified
        with ThreadPoolExecutor(max_workers=2) as pool:
            future_a = pool.submit(
                engine.generate_counterfactual_scenario, "scenario-a", "APPLY_PATCH"
            )
            self.assertTrue(entered.wait(3))
            scenario_b = engine.generate_counterfactual_scenario("scenario-b", "UNMODELED")
            release.set()
            scenario_a = future_a.result(timeout=10)

        self.assertTrue(scenario_a.counterfactual_outcome_verified)
        self.assertFalse(scenario_b.counterfactual_outcome_verified)
        self.assertEqual(
            engine.unverified_claims[scenario_a.scenario_id],
            ["APPLY_PATCH: system_status=secure"],
        )
        self.assertNotIn(scenario_b.scenario_id, engine.unverified_claims)

    def test_claims_from_one_scenario_are_not_reused_by_a_later_verified_scenario(self):
        class World:
            current_state = NS(state={"system_status": "vulnerable"})

            def simulate(self, actions):
                action = actions[0]
                claims = (
                    [{"action": action, "key": "system_status", "value": "secure"}]
                    if action == "APPLY_PATCH"
                    else []
                )
                return NS(verified_state={"system_status": "secure"}, claim_items=claims)

        engine = RealCounterfactualReasoningEngine(world_model=World())
        first = engine.generate_counterfactual_scenario("first", "APPLY_PATCH")
        second = engine.generate_counterfactual_scenario("second", "RESTORE_BACKUP")

        self.assertEqual(
            engine.unverified_claims[first.scenario_id],
            ["APPLY_PATCH: system_status=secure"],
        )
        self.assertNotIn(second.scenario_id, engine.unverified_claims)


if __name__ == "__main__":
    unittest.main()
