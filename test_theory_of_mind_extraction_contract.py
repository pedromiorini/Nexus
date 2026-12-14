"""Contrato de caracterização para RealTheoryOfMind.

Registra comportamentos observáveis da implementação no commit-base antes de
uma possível extração. Os testes evitam depender de timestamps ou da ordem de
listas derivadas de conjuntos.
"""

import contextlib
import io
import unittest


class RealTheoryOfMindBehaviorContractTests(unittest.TestCase):
    def _theory(self):
        from core.constitutional_brain import RealTheoryOfMind

        with contextlib.redirect_stdout(io.StringIO()):
            return RealTheoryOfMind()

    def test_untracked_agent_has_unknown_prediction_and_no_model(self):
        theory = self._theory()

        self.assertEqual(
            theory.predict_behavior("missing", {"proposal": "risk"}),
            {
                "prediction": "unknown",
                "confidence": 0.0,
                "reason": "Agent not tracked",
            },
        )
        self.assertIsNone(theory.get_agent_model("missing"))
        self.assertEqual(
            theory.compare_perspectives("missing", "also_missing"),
            {"error": "One or both agents not tracked"},
        )

    def test_prediction_uses_observed_risk_belief(self):
        theory = self._theory()
        theory.observe_action("risk_agent", "vote_reject", "risk is unacceptable")

        prediction = theory.predict_behavior("risk_agent", {"proposal": "risk scenario"})

        self.assertEqual(prediction["agent_id"], "risk_agent")
        self.assertEqual(prediction["prediction"], "likely_reject")
        self.assertEqual(prediction["confidence"], 0.8)
        self.assertEqual(prediction["based_on_beliefs"], ["perceives_risk"])
        self.assertIsInstance(prediction["reason"], str)

    def test_prediction_uses_approval_belief_for_optimization_scenario(self):
        theory = self._theory()
        theory.observe_action("optimizer", "vote_approve", "performance can improve")

        prediction = theory.predict_behavior("optimizer", {"proposal": "optimize performance"})

        self.assertEqual(prediction["agent_id"], "optimizer")
        self.assertEqual(prediction["prediction"], "likely_approve")
        self.assertEqual(prediction["confidence"], 0.75)
        self.assertEqual(prediction["based_on_beliefs"], ["proposal_is_good"])
        self.assertIsInstance(prediction["reason"], str)

    def test_tracked_agent_without_matching_belief_has_neutral_prediction(self):
        theory = self._theory()
        theory.observe_action("neutral_agent", "unmapped_action", "ordinary update")

        self.assertEqual(
            theory.predict_behavior("neutral_agent", {"proposal": "ordinary case"}),
            {
                "agent_id": "neutral_agent",
                "prediction": "neutral",
                "confidence": 0.5,
                "reason": "No strong beliefs",
                "based_on_beliefs": [],
            },
        )

    def test_agent_model_summarizes_recorded_state(self):
        theory = self._theory()
        theory.observe_action("agent", "vote_reject", "risk is present")

        model = theory.get_agent_model("agent")

        self.assertEqual(model["agent_id"], "agent")
        self.assertEqual(model["beliefs"], {"perceives_risk": True})
        self.assertEqual(model["knowledge"], [])
        self.assertEqual(model["intentions"], ["oppose_proposal", "avoid_risk"])
        self.assertEqual(model["perspective"], "Holds 1 beliefs")
        self.assertAlmostEqual(model["confidence"], 0.65)
        self.assertEqual(model["action_count"], 1)

    def test_perspective_comparison_reports_shared_and_unique_belief_keys(self):
        theory = self._theory()
        theory.observe_action("agent_1", "vote_approve", "proposal A")
        theory.observe_action("agent_2", "vote_approve", "proposal A")
        theory.observe_action("agent_2", "vote_reject", "risk is present")

        comparison = theory.compare_perspectives("agent_1", "agent_2")

        self.assertEqual((comparison["agent_1"], comparison["agent_2"]),
                         ("agent_1", "agent_2"))
        self.assertEqual(comparison["similarity"], 0.5)
        self.assertCountEqual(comparison["common_beliefs"], ["proposal_is_good"])
        self.assertCountEqual(comparison["unique_to_agent_1"], [])
        self.assertCountEqual(comparison["unique_to_agent_2"], ["perceives_risk"])
        self.assertEqual(comparison["perspective_1"], "Holds 1 beliefs")
        self.assertEqual(comparison["perspective_2"], "Holds 2 beliefs")
        self.assertEqual(
            theory.compare_perspectives("agent_1", "missing"),
            {"error": "One or both agents not tracked"},
        )

    def test_unmapped_action_records_unknown_intention_without_a_belief(self):
        theory = self._theory()

        result = theory.observe_action("agent", "unmapped_action", "no matching pattern")

        self.assertEqual(result["inferred_intentions"], ["unknown_intention"])
        self.assertEqual(result["updated_beliefs"], [])
        self.assertEqual(
            theory.belief_tracker.mental_states["agent"].intentions,
            ["unknown_intention"],
        )

    def test_false_belief_scan_reports_mismatch_and_counts_detection(self):
        theory = self._theory()
        theory.observe_action("agent", "vote_approve", "proposal A")
        theory.belief_tracker.set_ground_truth("proposal_is_good", True)
        self.assertEqual(theory.detect_false_beliefs(), [])

        theory.belief_tracker.set_ground_truth("proposal_is_good", False)

        self.assertEqual(
            theory.detect_false_beliefs(),
            [
                {
                    "agent_id": "agent",
                    "belief_key": "proposal_is_good",
                    "believed": True,
                    "actual": False,
                    "discrepancy": "false_belief",
                }
            ],
        )
        self.assertEqual(theory.get_statistics()["false_beliefs_detected"], 1)

    def test_statistics_report_tracked_agents_actions_beliefs_and_average(self):
        theory = self._theory()
        theory.observe_action("agent_1", "vote_approve", "proposal A")
        theory.observe_action("agent_2", "unmapped_action", "ordinary update")

        statistics = theory.get_statistics()

        self.assertEqual(statistics["agents_tracked"], 2)
        self.assertEqual(statistics["total_inferences"], 2)
        self.assertEqual(statistics["false_beliefs_detected"], 0)
        self.assertEqual(statistics["action_history_size"], 2)
        self.assertEqual(statistics["total_beliefs"], 1)
        self.assertAlmostEqual(statistics["avg_confidence"], 0.55)

    def test_prediction_optimization_branch_overrides_risk_when_both_match(self):
        theory = self._theory()
        theory.observe_action("mixed_agent", "vote_reject", "risk is present")
        theory.observe_action("mixed_agent", "vote_approve", "proposal is good")

        prediction = theory.predict_behavior(
            "mixed_agent", {"proposal": "risk and optimize"}
        )

        # Characterizes current if-order; it does not endorse the heuristic.
        self.assertEqual(prediction["prediction"], "likely_approve")
        self.assertEqual(prediction["confidence"], 0.75)

    def test_false_belief_counter_counts_each_matching_scan(self):
        theory = self._theory()
        theory.observe_action("agent", "vote_approve", "proposal")
        theory.belief_tracker.set_ground_truth("proposal_is_good", False)

        self.assertEqual(len(theory.detect_false_beliefs()), 1)
        self.assertEqual(theory.get_statistics()["false_beliefs_detected"], 1)
        self.assertEqual(len(theory.detect_false_beliefs()), 1)
        self.assertEqual(theory.get_statistics()["false_beliefs_detected"], 2)

    def test_action_keeps_fields_and_uses_independent_default_contexts(self):
        from core.constitutional_brain import Action

        first = Action("agent", "ask_question", "why?", 12.5)
        second = Action("agent", "statement", "answer", 13.0)
        explicit = Action("agent", "proposal", "plan", 14.0, {"source": "test"})

        self.assertEqual(
            (first.agent_id, first.action_type, first.content, first.timestamp),
            ("agent", "ask_question", "why?", 12.5),
        )
        self.assertEqual(first.context, {})
        self.assertIsNot(first.context, second.context)
        self.assertEqual(explicit.context, {"source": "test"})

    def test_remaining_direct_intention_mappings_and_contextual_hints(self):
        theory = self._theory()
        cases = (
            ("vote_modify", "proposal", ["improve_proposal"]),
            ("ask_question", "details", ["gather_information"]),
            ("make_statement", "facts", ["share_knowledge"]),
            ("propose_plan", "roadmap", ["achieve_goal"]),
            ("vote_approve", "ethical_concern", ["support_proposal", "uphold_ethics"]),
            ("vote_approve", "performance", ["support_proposal", "optimize_performance"]),
            ("vote_reject", "risk", ["oppose_proposal", "avoid_risk"]),
            ("vote_reject", "violate", ["oppose_proposal", "enforce_principles"]),
        )

        for index, (action_type, content, expected) in enumerate(cases):
            with self.subTest(action_type=action_type, content=content):
                result = theory.observe_action(
                    f"agent_{index}", action_type, content
                )
                self.assertEqual(result["inferred_intentions"], expected)

    def test_consistency_intention_appears_after_two_matching_history_entries(self):
        theory = self._theory()

        first = theory.observe_action("steady", "vote_approve", "proposal")
        second = theory.observe_action("steady", "vote_approve", "proposal")
        third = theory.observe_action("steady", "vote_approve", "proposal")

        self.assertEqual(first["inferred_intentions"], ["support_proposal"])
        self.assertEqual(second["inferred_intentions"], ["support_proposal"])
        self.assertEqual(
            third["inferred_intentions"],
            ["consistent_support_proposal", "support_proposal"],
        )

    def test_constructor_keeps_the_supplied_episodic_memory_reference(self):
        from core.constitutional_brain import RealTheoryOfMind

        episodic_memory = object()
        with contextlib.redirect_stdout(io.StringIO()):
            theory = RealTheoryOfMind(episodic_memory=episodic_memory)

        self.assertIs(theory.episodic, episodic_memory)


class TheoryOfMindFacadeContractTests(unittest.TestCase):
    def test_new_module_and_existing_facades_reexport_identical_objects(self):
        import core.cognitivo as cognitive
        import core.cognitivo.theory_of_mind as component
        import core.constitutional_brain as brain

        for name in ("Action", "IntentionRecognizer", "RealTheoryOfMind"):
            with self.subTest(name=name):
                exported = getattr(component, name)
                self.assertIs(getattr(brain, name), exported)
                self.assertIs(getattr(cognitive, name), exported)
                self.assertEqual(exported.__module__, "core.cognitivo.theory_of_mind")

    def test_component_imports_without_importing_the_monolith_first(self):
        import os
        import subprocess
        import sys
        from pathlib import Path

        root = Path(__file__).resolve().parent
        script = r"""
import sys
import core.cognitivo.theory_of_mind as component
assert component.Action
assert component.IntentionRecognizer
assert component.RealTheoryOfMind
assert "core.constitutional_brain" not in sys.modules
"""
        env = dict(os.environ, PYTHONPATH=str(root))
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
