"""Medição de latência MCTS isolada dos contratos semânticos usados por mutação."""
import random
import time
import unittest

from core.cognitivo.causal_world_model import RealWorldModelSimulator
from core.cognitivo.mcts_planner import RealMCTSPlanner
from test_mcts_world_effects_contract import GOAL, SEEDS
from test_mcts_expected_reward_contract import GOAL as ER_GOAL, SEEDS as ER_SEEDS


class MCTSWorldEffectsPerformanceContractTests(unittest.TestCase):
    def test_mw8_planning_time_p95(self):
        times = []
        for seed in SEEDS:
            random.seed(seed)
            planner = RealMCTSPlanner(world_model=RealWorldModelSimulator(), max_depth=5)
            t0 = time.perf_counter()
            planner.plan(GOAL, max_iterations=200)
            times.append(time.perf_counter() - t0)
        times.sort()
        self.assertLessEqual(times[int(0.95 * len(times)) - 1], 0.10, times)

    def test_er8_planning_time_p95(self):
        times = []
        for seed in ER_SEEDS:
            random.seed(seed)
            planner = RealMCTSPlanner(world_model=RealWorldModelSimulator(), max_depth=5)
            t0 = time.perf_counter()
            planner.plan(ER_GOAL, max_iterations=200)
            times.append(time.perf_counter() - t0)
        times.sort()
        self.assertLessEqual(times[int(0.95 * len(times)) - 1], 0.10, times)


if __name__ == "__main__":
    unittest.main()
