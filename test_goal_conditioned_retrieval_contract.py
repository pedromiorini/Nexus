"""Characterization contract for the existing POST 58 goal retrieval behavior."""
import contextlib
import io
import time
import unittest
from unittest.mock import patch

import core.constitutional_brain as brain


class GoalConditionedRetrievalBehaviorContractTests(unittest.TestCase):
    def _retriever(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return brain.RealGoalConditionedRetrieval()

    def test_initial_working_self_defaults_and_statistics(self):
        started = time.time()
        retriever = self._retriever()
        finished = time.time()

        self.assertIs(type(retriever.working_self), brain.WorkingSelf)
        self.assertEqual(
            retriever.working_self.current_goals,
            ["understand", "learn", "communicate"],
        )
        self.assertEqual(
            retriever.working_self.active_concerns,
            ["coherence", "accuracy", "helpfulness"],
        )
        self.assertEqual(
            retriever.working_self.goal_priorities,
            {"understand": 0.9, "learn": 0.8, "communicate": 0.85},
        )
        self.assertEqual(retriever.working_self.temporal_focus, "present")
        self.assertEqual(retriever.working_self.self_relevance_threshold, 0.3)
        self.assertLessEqual(started, retriever.working_self.last_updated)
        self.assertLessEqual(retriever.working_self.last_updated, finished)
        self.assertEqual(retriever.goals_tracked, 0)
        self.assertEqual(
            retriever.get_statistics(),
            {
                "total_goal_gated_retrievals": 0,
                "avg_relevance_boost": 0.0,
                "active_goals": 3,
                "goals_tracked": 0,
                "goal_memory_mappings": 0,
            },
        )

    def test_update_merges_goals_uniform_priorities_and_preserves_concerns(self):
        retriever = self._retriever()
        old_working_self = retriever.working_self
        old_concerns = old_working_self.active_concerns
        started = time.time()

        retriever.update_working_self(["write", "learn"], priorities={}, temporal_focus="future")

        updated = retriever.working_self
        self.assertEqual(
            set(updated.current_goals),
            {"understand", "learn", "communicate", "write"},
        )
        self.assertEqual(len(updated.current_goals), 4)
        self.assertIs(updated.active_concerns, old_concerns)
        self.assertEqual(updated.goal_priorities["understand"], 0.9)
        self.assertEqual(updated.goal_priorities["communicate"], 0.85)
        self.assertEqual(updated.goal_priorities["learn"], 0.7)
        self.assertEqual(updated.goal_priorities["write"], 0.7)
        self.assertEqual(updated.temporal_focus, "future")
        self.assertEqual(updated.self_relevance_threshold, old_working_self.self_relevance_threshold)
        self.assertGreaterEqual(updated.last_updated, started)
        self.assertEqual(retriever.goals_tracked, 4)

    def test_update_merges_explicit_priorities_including_unlisted_goal_keys(self):
        retriever = self._retriever()

        retriever.update_working_self(
            ["plan"], priorities={"understand": 0.1, "external": 1.25}, temporal_focus="past"
        )

        self.assertIn("plan", retriever.working_self.current_goals)
        self.assertEqual(retriever.working_self.goal_priorities["understand"], 0.1)
        self.assertEqual(retriever.working_self.goal_priorities["external"], 1.25)
        self.assertEqual(retriever.working_self.goal_priorities["learn"], 0.8)
        self.assertEqual(retriever.working_self.temporal_focus, "past")

    def test_relevance_scores_and_alignment_labels_keep_current_heuristics(self):
        retriever = self._retriever()

        learning = retriever._assess_goal_memory_relevance(1, "learn", "discover new facts")
        communication = retriever._assess_goal_memory_relevance(2, "communicate", "explain this")
        understanding = retriever._assess_goal_memory_relevance(3, "understand", "why is this so")
        neutral = retriever._assess_goal_memory_relevance(4, "learn", "unrelated words")

        self.assertEqual(
            (learning.memory_id, learning.goal, learning.relevance_score, learning.alignment_type,
             learning.justification),
            (1, "learn", 0.8, "supports", "Learning-oriented query matches learning goal"),
        )
        self.assertEqual((communication.relevance_score, communication.alignment_type), (0.85, "supports"))
        self.assertEqual((understanding.relevance_score, understanding.alignment_type), (0.75, "supports"))
        self.assertEqual(
            (neutral.relevance_score, neutral.alignment_type, neutral.justification),
            (0.5, "neutral", ""),
        )

    def test_threshold_is_inclusive_and_retrieval_ranks_with_stable_ties_and_top_k(self):
        retriever = self._retriever()
        retriever.working_self.current_goals = ["rank"]
        retriever.working_self.goal_priorities = {"rank": 1.0}
        retriever.working_self.self_relevance_threshold = 0.5
        scores = {10: 0.1, 20: 0.8, 30: 0.8, 40: 0.5}

        def score(memory_id, goal, query):
            return brain.GoalRelevanceScore(
                memory_id=memory_id,
                goal=goal,
                relevance_score=scores[memory_id],
                alignment_type="neutral",
                justification=query,
            )

        with patch.object(retriever, "_assess_goal_memory_relevance", side_effect=score):
            result = retriever.goal_gated_retrieval("query", [10, 20, 30, 40], top_k=2)

        self.assertEqual(result, [20, 30])
        self.assertEqual(retriever.total_goal_gated_retrievals, 1)
        self.assertAlmostEqual(retriever.avg_relevance_boost, (0.8 + 0.8 + 0.5) / 3 / 2)

    def test_threshold_boundary_and_zero_top_k(self):
        retriever = self._retriever()
        retriever.working_self.current_goals = ["learn"]
        retriever.working_self.goal_priorities = {"learn": 1.0}
        retriever.working_self.self_relevance_threshold = 0.8

        self.assertEqual(retriever.goal_gated_retrieval("discover", [7]), [7])
        retriever.working_self.self_relevance_threshold = 0.800001
        self.assertEqual(retriever.goal_gated_retrieval("discover", [7]), [])
        retriever.working_self.self_relevance_threshold = 0.0
        self.assertEqual(retriever.goal_gated_retrieval("discover", [7], top_k=0), [])
        self.assertEqual(retriever.total_goal_gated_retrievals, 3)

    def test_relevance_scores_are_appended_to_goal_cache_and_only_supports_are_returned(self):
        retriever = self._retriever()
        retriever.working_self.current_goals = ["learn"]
        retriever.working_self.goal_priorities = {"learn": 1.0}

        self.assertEqual(retriever.goal_gated_retrieval("discover", [11]), [11])
        self.assertEqual(retriever.goal_gated_retrieval("unrelated", [12]), [12])
        cached = retriever.goal_memory_relevance["learn"]
        self.assertEqual(len(cached), 2)
        self.assertTrue(all(type(score) is brain.GoalRelevanceScore for score in cached))
        self.assertEqual([score.memory_id for score in cached], [11, 12])
        self.assertEqual([score.alignment_type for score in cached], ["supports", "neutral"])
        self.assertEqual(retriever.get_goal_aligned_memories("learn"), [11])
        self.assertEqual(retriever.get_goal_aligned_memories("missing"), [])

    def test_goal_aligned_memories_sort_filter_supports_and_apply_limit(self):
        retriever = self._retriever()
        retriever.goal_memory_relevance["g"] = [
            brain.GoalRelevanceScore(1, "g", 0.95, "conflicts", ""),
            brain.GoalRelevanceScore(2, "g", 0.6, "supports", ""),
            brain.GoalRelevanceScore(3, "g", 0.8, "supports", ""),
            brain.GoalRelevanceScore(4, "g", 0.7, "neutral", ""),
        ]

        self.assertEqual(retriever.get_goal_aligned_memories("g"), [3, 2])
        self.assertEqual(retriever.get_goal_aligned_memories("g", limit=1), [3])
        self.assertEqual(retriever.get_goal_aligned_memories("g", limit=0), [])

    def test_zero_goals_use_base_relevance_and_statistics_report_no_active_goals(self):
        retriever = self._retriever()
        retriever.working_self.current_goals = []
        retriever.working_self.self_relevance_threshold = 0.5

        self.assertEqual(retriever.goal_gated_retrieval("query", [8, 9], top_k=1), [8])
        self.assertEqual(retriever.goal_memory_relevance, {})
        self.assertEqual(retriever.get_statistics(), {
            "total_goal_gated_retrievals": 1,
            "avg_relevance_boost": 0.25,
            "active_goals": 0,
            "goals_tracked": 0,
            "goal_memory_mappings": 0,
        })


if __name__ == "__main__":
    unittest.main()
