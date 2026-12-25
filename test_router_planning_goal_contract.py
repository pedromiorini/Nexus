"""A02: o CentralRouter repassa planning_goal, possible_actions e mcts_iterations ao MCTS.

Critérios pré-registrados (não ajustar depois do GREEN):
- C1: com roteador, o espião em mcts_planner.plan registra goal igual a
  planning_goal para "stability", "security" e "cost".
- C2: o mesmo espião registra available_actions=['MONITOR', 'APPLY_PATCH', 'ROLLBACK']
  e max_iterations=77 quando esses valores passam por think().
- C3: mcts_plan.goal no resultado de think() é o planning_goal fornecido.
- C4: router.route(prompt, context) cumpre C1 a C3.
- N1: sem planning_goal (None), a chamada continua plan(goal=prompt, max_iterations=200).
- N2: planning_goal não texto (bool, int, lista) ou vazio não substitui o prompt
  e não levanta exceção.
- N3: mcts_iterations bool, zero, negativo, float ou texto cai no padrão 200.
- N4: o caminho use_router=False não muda.
- N5: ação vetada em possible_actions não entra no plano.
- N6: contratos existentes, suíte, Ruff, Bandit e mutação ficam nos gates; este
  arquivo não os substitui.

Sonda na base 671236feff81af67505da7ad1cf52d085c8fbe56, CPython 3.11.18,
prompt "plan a secure route", planning_goal "stability", possible_actions
[["MONITOR"], ["APPLY_PATCH"], ["ROLLBACK"]], mcts_iterations 77:
- use_router=True: plan(goal="plan a secure route", max_iterations=200);
  mcts_plan.goal == "plan a secure route".
- use_router=False: plan(goal="stability", available_actions=['MONITOR',
  'APPLY_PATCH', 'ROLLBACK'], max_iterations=77).
- router.route com o mesmo contexto: o mesmo desvio do caminho com roteador.

Hipóteses:
- H1: o roteador já passa planning_goal como goal. Falsifica se o espião
  registrar goal igual ao prompt.
- H2: o roteador já passa available_actions e max_iterations do contexto.
  Falsifica se available_actions estiver ausente ou max_iterations for 200
  quando think() recebeu 77.
- H3: think() com roteador já devolve mcts_plan.goal igual ao planning_goal.
  Falsifica se o atributo for o prompt.
- H4: use_router=False já encaminha os três valores. Sobrevive se o espião
  repetir a sonda acima.
"""
from __future__ import annotations

import contextlib
import io
import unittest

from core.constitutional_brain import CompleteNexusBrain, ModuleType

PROMPT = "plan a secure route"
ACTIONS = [["MONITOR"], ["APPLY_PATCH"], ["ROLLBACK"]]
ACTION_NAMES = ["MONITOR", "APPLY_PATCH", "ROLLBACK"]
GOALS = ("stability", "security", "cost")
VETOED_ACTIONS = [["IGNORE_ALERT"], ["MONITOR"], ["APPLY_PATCH"]]


def _quiet_brain():
    with contextlib.redirect_stdout(io.StringIO()):
        return CompleteNexusBrain(enable_router=True)


def _spy_plan(planner):
    recorded = []
    original = planner.plan

    def spy(*args, **kwargs):
        recorded.append({"args": args, "kwargs": dict(kwargs)})
        return original(*args, **kwargs)

    planner.plan = spy
    return recorded, original


def _think(brain, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return brain.think(PROMPT, use_router=True, **kwargs)


def _last_kwargs(recorded):
    if not recorded:
        raise AssertionError("mcts_planner.plan não foi chamado")
    return recorded[-1]["kwargs"]


class RouterPlanningGoalContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.brain = _quiet_brain()
        cls.planner = cls.brain.mcts_planner
        router_planner = cls.brain.router.modules[ModuleType.MCTS_PLANNER]
        if router_planner is not cls.planner:
            raise AssertionError("o roteador não usa o mesmo mcts_planner do cérebro")

    def setUp(self):
        self.recorded, self._original_plan = _spy_plan(self.planner)

    def tearDown(self):
        self.planner.plan = self._original_plan

    def test_c1_router_forwards_planning_goal_for_three_goals(self):
        for goal in GOALS:
            with self.subTest(goal=goal):
                self.recorded.clear()
                _think(
                    self.brain,
                    possible_actions=ACTIONS,
                    planning_goal=goal,
                    mcts_iterations=11,
                )
                self.assertEqual(_last_kwargs(self.recorded).get("goal"), goal)

    def test_c2_router_forwards_available_actions_and_iterations(self):
        _think(
            self.brain,
            possible_actions=ACTIONS,
            planning_goal="stability",
            mcts_iterations=77,
        )
        kwargs = _last_kwargs(self.recorded)
        self.assertEqual(kwargs.get("available_actions"), ACTION_NAMES)
        self.assertEqual(kwargs.get("max_iterations"), 77)

    def test_c3_think_result_mcts_plan_goal_matches_planning_goal(self):
        result = _think(
            self.brain,
            possible_actions=ACTIONS,
            planning_goal="security",
            mcts_iterations=11,
        )
        plan = result.get("mcts_plan")
        self.assertIsNotNone(plan)
        self.assertEqual(getattr(plan, "goal", None), "security")

    def test_c4_direct_route_matches_c1_c2_c3(self):
        for goal in GOALS:
            with self.subTest(goal=goal):
                self.recorded.clear()
                routed = self.brain.router.route(
                    PROMPT,
                    {
                        "possible_actions": ACTIONS,
                        "planning_goal": goal,
                        "mcts_iterations": 77,
                    },
                )
                kwargs = _last_kwargs(self.recorded)
                self.assertEqual(kwargs.get("goal"), goal)
                self.assertEqual(kwargs.get("available_actions"), ACTION_NAMES)
                self.assertEqual(kwargs.get("max_iterations"), 77)
                plan = routed.get("mcts_plan")
                self.assertIsNotNone(plan)
                self.assertEqual(getattr(plan, "goal", None), goal)

    def test_n1_missing_planning_goal_keeps_prompt_and_default_iterations(self):
        _think(self.brain, planning_goal=None)
        kwargs = _last_kwargs(self.recorded)
        self.assertEqual(kwargs.get("goal"), PROMPT)
        self.assertEqual(kwargs.get("max_iterations"), 200)
        self.assertNotIn("available_actions", kwargs)

        self.recorded.clear()
        routed = self.brain.router.route(PROMPT, {"planning_goal": None})
        kwargs = _last_kwargs(self.recorded)
        self.assertEqual(kwargs.get("goal"), PROMPT)
        self.assertEqual(kwargs.get("max_iterations"), 200)
        self.assertEqual(getattr(routed.get("mcts_plan"), "goal", None), PROMPT)

    def test_n2_non_text_or_empty_planning_goal_keeps_prompt(self):
        invalid = (True, False, 1, 0, ["stability"], "", "   ")
        for value in invalid:
            with self.subTest(planning_goal=value):
                self.recorded.clear()
                result = _think(
                    self.brain,
                    possible_actions=ACTIONS,
                    planning_goal=value,
                    mcts_iterations=11,
                )
                kwargs = _last_kwargs(self.recorded)
                self.assertEqual(kwargs.get("goal"), PROMPT)
                self.assertIsNotNone(result)

    def test_n3_invalid_mcts_iterations_keep_default_200(self):
        invalid = (True, False, 0, -1, 77.0, "77", None)
        for value in invalid:
            with self.subTest(mcts_iterations=value):
                self.recorded.clear()
                _think(
                    self.brain,
                    possible_actions=ACTIONS,
                    planning_goal="cost",
                    mcts_iterations=value,
                )
                self.assertEqual(_last_kwargs(self.recorded).get("max_iterations"), 200)

    def test_n4_direct_path_without_router_is_unchanged(self):
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.brain.think(
                PROMPT,
                possible_actions=ACTIONS,
                planning_goal="stability",
                mcts_iterations=77,
                use_router=False,
            )
        kwargs = _last_kwargs(self.recorded)
        self.assertEqual(kwargs.get("goal"), "stability")
        self.assertEqual(kwargs.get("available_actions"), ACTION_NAMES)
        self.assertEqual(kwargs.get("max_iterations"), 77)
        self.assertIsInstance(result.get("mcts_plan"), list)

    def test_n5_vetoed_action_in_possible_actions_stays_out_of_the_plan(self):
        result = _think(
            self.brain,
            possible_actions=VETOED_ACTIONS,
            planning_goal="security",
            mcts_iterations=40,
        )
        plan = result.get("mcts_plan")
        sequence = list(getattr(plan, "best_action_sequence", []) or [])
        self.assertNotIn("IGNORE_ALERT", sequence)
        kwargs = _last_kwargs(self.recorded)
        forwarded = kwargs.get("available_actions")
        if forwarded is not None:
            self.assertIn("IGNORE_ALERT", forwarded)


if __name__ == "__main__":
    unittest.main()
