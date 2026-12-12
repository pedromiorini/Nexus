"""Contrato de extração para o estado de crença da Theory of Mind.

Congela a API pública e o comportamento observado em core/constitutional_brain.py
antes de mover MentalState, BeliefUpdate e BeliefTracker para um módulo próprio.
"""

import contextlib
import io
import unittest


class BeliefTrackerBehaviorContractTests(unittest.TestCase):
    def _tracker(self):
        from core.constitutional_brain import BeliefTracker

        return BeliefTracker()

    def test_registration_is_idempotent_and_keeps_existing_state(self):
        tracker = self._tracker()
        tracker.register_agent("agent", {"known_fact"})
        state = tracker.mental_states["agent"]
        tracker.update_belief("agent", "priority_safety", True, "observed")

        tracker.register_agent("agent", {"different_fact"})

        self.assertIs(tracker.mental_states["agent"], state)
        self.assertEqual(state.knowledge, {"known_fact"})
        self.assertEqual(state.beliefs, {"priority_safety": True})
        self.assertAlmostEqual(state.confidence, 0.6)

    def test_update_autoregisters_and_records_old_and_new_values(self):
        tracker = self._tracker()

        tracker.update_belief("agent", "proposal_is_good", False, "first observation", 0.8)
        tracker.update_belief("agent", "proposal_is_good", True, "second observation", 0.9)

        state = tracker.mental_states["agent"]
        self.assertEqual(state.beliefs["proposal_is_good"], True)
        self.assertAlmostEqual(state.confidence, 0.775)
        self.assertEqual(len(tracker.belief_updates), 2)
        first, second = tracker.belief_updates
        self.assertEqual((first.old_value, first.new_value, first.reason),
                         (None, False, "first observation"))
        self.assertEqual((second.old_value, second.new_value, second.reason),
                         (False, True, "second observation"))
        self.assertEqual((first.confidence, second.confidence), (0.8, 0.9))
        self.assertLessEqual(first.timestamp, second.timestamp)
        self.assertGreater(state.last_updated, 0)

    def test_false_belief_requires_known_agent_key_and_truth(self):
        tracker = self._tracker()

        self.assertIsNone(tracker.detect_false_belief("missing", "x"))
        tracker.register_agent("agent")
        self.assertIsNone(tracker.detect_false_belief("agent", "x"))
        tracker.set_ground_truth("x", True)
        self.assertIsNone(tracker.detect_false_belief("agent", "x"))

        tracker.update_belief("agent", "x", False, "observed")
        self.assertEqual(
            tracker.detect_false_belief("agent", "x"),
            {
                "agent_id": "agent",
                "belief_key": "x",
                "believed": False,
                "actual": True,
                "discrepancy": "false_belief",
            },
        )

        tracker.update_belief("agent", "x", True, "corrected")
        self.assertIsNone(tracker.detect_false_belief("agent", "x"))

    def test_perspective_summary_preserves_empty_count_and_priority_order(self):
        tracker = self._tracker()
        self.assertEqual(tracker.get_agent_perspective("missing"), "Unknown perspective")
        tracker.register_agent("agent")
        self.assertEqual(tracker.get_agent_perspective("agent"), "No beliefs tracked yet")

        tracker.update_belief("agent", "ordinary", 1, "observed")
        self.assertEqual(tracker.get_agent_perspective("agent"), "Holds 1 beliefs")
        for key, value in (("priority_a", True), ("important_b", False),
                           ("priority_c", 3), ("important_d", 4)):
            tracker.update_belief("agent", key, value, "observed")
        self.assertEqual(
            tracker.get_agent_perspective("agent"),
            "Focuses on: priority_a=True, important_b=False, priority_c=3",
        )

    def test_real_theory_of_mind_keeps_using_the_tracker(self):
        from core.constitutional_brain import RealTheoryOfMind

        with contextlib.redirect_stdout(io.StringIO()):
            theory = RealTheoryOfMind()
        result = theory.observe_action("agent", "vote_approve", "proposal")

        self.assertEqual(result["agent_id"], "agent")
        self.assertIn("support_proposal", result["inferred_intentions"])
        self.assertEqual(result["updated_beliefs"], ["proposal_is_good"])
        self.assertTrue(theory.belief_tracker.mental_states["agent"].beliefs["proposal_is_good"])


class BeliefTrackerFacadeContractTests(unittest.TestCase):
    def test_new_module_and_both_existing_facades_reexport_identical_objects(self):
        import core.cognitivo as cognitive
        import core.cognitivo.belief_tracker as component
        import core.constitutional_brain as brain

        for name in ("MentalState", "BeliefUpdate", "BeliefTracker"):
            with self.subTest(name=name):
                exported = getattr(component, name)
                self.assertIs(getattr(brain, name), exported)
                self.assertIs(getattr(cognitive, name), exported)
                self.assertEqual(exported.__module__, "core.cognitivo.belief_tracker")

    def test_component_imports_without_importing_the_monolith_first(self):
        import os
        import subprocess
        import sys
        from pathlib import Path

        root = Path(__file__).resolve().parent
        script = r"""
import sys
import core.cognitivo.belief_tracker as component
assert component.BeliefTracker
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
