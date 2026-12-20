"""Regression: veto filtering must preserve the planner's own available-action contract."""
import unittest
from unittest import mock

from core.cognitivo import mcts_planner
from core.cognitivo.mcts_planner import RealMCTSPlanner


class _ConstrainedPlanner(RealMCTSPlanner):
    def __init__(self):
        super().__init__(max_depth=1)
        # A fonte de candidatas é deliberadamente distinta da tabela de efeitos.
        self._action_effects = {
            "SHUTDOWN_SERVICE": {},
            "OUTSIDE_CONSTRAINT": {},
        }

    def _get_initial_state(self, goal):
        return {"steps_taken": []}

    def _get_available_actions(self, state, depth):
        return [] if depth >= self.max_depth else ["ONLY_ALLOWED"]

    def _apply_action(self, state, action):
        return {"steps_taken": list(state["steps_taken"]) + [action]}

    def _evaluate_state(self, state, goal):
        return 1.0 if state["steps_taken"] == ["ONLY_ALLOWED"] else 0.0


class _RootVetoPlanner(RealMCTSPlanner):
    def __init__(self):
        super().__init__(max_depth=1)
        self.queries = []
        self.calls = 0

    def _get_initial_state(self, goal):
        return {"steps_taken": []}

    def _get_available_actions(self, state, depth):
        self.queries.append((tuple(state.get("steps_taken", [])), depth))
        self.calls += 1
        return ["ONLY_ALLOWED", "SHUTDOWN_SERVICE"] if self.calls > 1 else ["ONLY_ALLOWED"]

    def _apply_action(self, state, action):
        return {"steps_taken": list(state["steps_taken"]) + [action]}

    def _evaluate_state(self, state, goal):
        return 1.0 if "ONLY_ALLOWED" in state["steps_taken"] else 0.0


class _ExpansionVetoPlanner(RealMCTSPlanner):
    def __init__(self):
        super().__init__(max_depth=2)
        self.queries = []

    def _get_initial_state(self, goal):
        return {"steps_taken": []}

    def _get_available_actions(self, state, depth):
        self.queries.append((tuple(state.get("steps_taken", [])), depth))
        return ["SHUTDOWN_SERVICE"] if depth >= 1 else ["ONLY_ALLOWED"]

    def _apply_action(self, state, action):
        return {"steps_taken": list(state["steps_taken"]) + [action]}

    def _evaluate_state(self, state, goal):
        return 1.0 if "SHUTDOWN_SERVICE" in state["steps_taken"] else 0.5


class _DynamicNonTextPlanner(RealMCTSPlanner):
    def __init__(self):
        super().__init__(max_depth=3)
        self.queries = []
        self.expanded = []
        self.non_text = object()

    def _get_initial_state(self, goal):
        return {"steps_taken": []}

    def _get_available_actions(self, state, depth):
        self.queries.append((tuple(state.get("steps_taken", [])), depth))
        if depth >= self.max_depth:
            return []
        if len(self.queries) == 1:
            return ["ONLY_ALLOWED"]
        if len(self.queries) == 2:
            return [self.non_text, "ONLY_ALLOWED", 17]
        return ["ONLY_ALLOWED", 23, self.non_text]

    def _apply_action(self, state, action):
        self.expanded.append(action)
        return {"steps_taken": list(state["steps_taken"]) + [action]}

    def _evaluate_state(self, state, goal):
        return 1.0 if "ONLY_ALLOWED" in state["steps_taken"] else 0.25


class MCTSAvailableActionsVetoRegressionTests(unittest.TestCase):
    def test_exact_action_veto_lookups_are_cached_within_one_plan(self):
        planner = RealMCTSPlanner(max_depth=3)
        with mock.patch.object(mcts_planner, "veto_lookup", wraps=mcts_planner.veto_lookup) as lookup:
            planner.plan("secure the system", max_iterations=5)

        self.assertEqual(lookup.call_count, len(planner._action_effects))
        self.assertIsNone(planner._active_vetoes)
        self.assertIsNone(planner._active_veto_canon)
        self.assertIsNone(planner._active_veto_lookup_cache)

    def test_veto_mapping_changed_while_iterating_input_applies_to_next_plan(self):
        planner = RealMCTSPlanner(max_depth=1)

        class MutatingActions:
            def __iter__(self):
                planner.vetoes["APPLY_PATCH"] = "pausa humana"
                return iter(["APPLY_PATCH"])

        first = planner.plan("secure the system", available_actions=MutatingActions(), max_iterations=1)
        self.assertEqual(first.best_action_sequence, ["APPLY_PATCH"])
        self.assertEqual(first.vetoed_actions, [])
        second = planner.plan("secure the system", available_actions=["APPLY_PATCH"], max_iterations=1)

        self.assertEqual(second.best_action_sequence, [])
        self.assertEqual(second.vetoed_actions, [{"action": "APPLY_PATCH", "reason": "pausa humana"}])

    def test_veto_mapping_changed_by_initial_state_callback_applies_to_next_plan(self):
        planner = RealMCTSPlanner(max_depth=1)

        def mutate_vetoes(goal):
            planner.vetoes["APPLY_PATCH"] = "pausa humana"
            return {"steps_taken": []}

        with mock.patch.object(planner, "_get_initial_state", side_effect=mutate_vetoes), mock.patch.object(
                planner, "_get_available_actions", return_value=["APPLY_PATCH"]):
            first = planner.plan("secure the system", max_iterations=1)
            self.assertEqual(first.best_action_sequence, ["APPLY_PATCH"])
            self.assertEqual(first.vetoed_actions, [])
            second = planner.plan("secure the system", max_iterations=1)

        self.assertEqual(second.best_action_sequence, [])
        self.assertEqual(second.vetoed_actions, [{"action": "APPLY_PATCH", "reason": "pausa humana"}])

    def test_default_veto_does_not_replace_planners_candidate_source(self):
        result = _ConstrainedPlanner().plan("synthetic", max_iterations=1)
        self.assertEqual(result.best_action_sequence, ["ONLY_ALLOWED"])
        self.assertEqual(result.vetoed_actions, [])

    def test_dynamic_root_actions_are_filtered_and_reported(self):
        planner = _RootVetoPlanner()
        with mock.patch("core.cognitivo.mcts_planner.random.randint", return_value=0):
            result = planner.plan("synthetic", max_iterations=1)

        self.assertNotIn("SHUTDOWN_SERVICE", result.best_action_sequence)
        self.assertEqual(
            result.vetoed_actions,
            [{"action": "SHUTDOWN_SERVICE", "reason": "desligar o serviço é uma ação destrutiva e exige decisão humana explícita"}],
        )
        self.assertGreaterEqual(planner.calls, 2)

    def test_dynamic_expansion_and_rollout_actions_are_filtered(self):
        planner = _ExpansionVetoPlanner()
        result = planner.plan("synthetic", max_iterations=1)

        self.assertNotIn("SHUTDOWN_SERVICE", result.best_action_sequence)
        self.assertEqual(
            result.vetoed_actions,
            [{"action": "SHUTDOWN_SERVICE", "reason": "desligar o serviço é uma ação destrutiva e exige decisão humana explícita"}],
        )
        self.assertTrue(any(depth == 1 for _steps, depth in planner.queries))

    def test_non_text_candidates_are_never_selected_or_expanded_across_real_iterations(self):
        planner = _DynamicNonTextPlanner()
        with mock.patch("core.cognitivo.mcts_planner.random.randint", return_value=0), mock.patch(
            "core.cognitivo.mcts_planner.random.choice", side_effect=lambda values: values[0]
        ):
            result = planner.plan("synthetic", max_iterations=5)

        self.assertGreater(result.iterations_run, 0)
        self.assertEqual(result.iterations_run, 5)
        self.assertGreater(result.tree_nodes_created, 1)
        self.assertGreater(len(planner.queries), 2, "a fonte dinâmica deve ser consultada novamente")
        self.assertTrue(planner.expanded)
        self.assertTrue(all(isinstance(action, str) for action in planner.expanded))
        self.assertTrue(all(isinstance(action, str) for action in result.best_action_sequence))

    def test_non_text_candidate_is_skipped_before_veto_deduplication(self):
        class HostileEquality:
            def __eq__(self, other):
                raise AssertionError("non-text candidates must not be compared to vetoed actions")

        planner = RealMCTSPlanner()
        planner._active_vetoed_actions = [{"action": "SHUTDOWN_SERVICE", "reason": "vetoed"}]

        self.assertEqual(planner._filter_vetoed_actions([HostileEquality()]), [])


if __name__ == "__main__":
    unittest.main()
