"""Contrato: RealSwarmIntelligence recusa num_agents inválido na construção.

Sonda na base ``1fb7f8f764861e16efd8d582e8af651f7842770c``, CPython 3.11.18,
produção ainda a da base. ``RealSwarmIntelligence.__init__`` grava os agentes
com ``base[:num_agents]`` sem guarda:

- default ``5``, ``0``, ``1`` e ``2`` constroem; ``0`` deixa a lista vazia e
  ``deliberate`` levanta ``ValueError: deliberation requires at least one swarm agent``.
- ``6`` e ``10`` constroem e ficam com os cinco agentes da base.
- ``-1`` constrói com quatro agentes; ``-2`` constrói com três.
- ``True`` constrói com um agente; ``False`` constrói com zero.
- ``None`` constrói com os cinco agentes (fatia aberta).
- ``1.5``, ``5.0`` e ``\"5\"`` levantam ``TypeError`` da fatia.

Hipóteses:
- H1: num_agents inválido já era ``ValueError``
  ``num_agents deve ser inteiro >= 0`` no ``__init__``. Falsifica se o
  construtor devolve instância ou se a mensagem é outra.
- H2: bool já era recusado, apesar de ser subclasse de ``int``. Falsifica
  se ``True`` ou ``False`` constroem.
- H3: negativo e ``None`` já eram recusados. Falsifica se constroem.
- H4: default ``5``, ``0``, ``1``, ``2`` e inteiro ``>= 6`` preservam o
  caminho medido, inclusive o teto silencioso de cinco agentes e o pickle
  da instância válida. Falsifica se passam a levantar, se o teto deixa de
  valer ou se o unpickle perde os agentes.
"""
from __future__ import annotations

import pickle
import unittest

from hypothesis import given, settings, strategies as st

from core.cognitivo.swarm_intelligence import RealSwarmIntelligence

_MESSAGE = "num_agents deve ser inteiro >= 0"
_BAD = (
    -1,
    -2,
    True,
    False,
    1.5,
    5.0,
    "5",
    None,
)


def ids(swarm):
    return [agent.agent_id for agent in swarm.agents]


class SwarmNumAgentsContractTests(unittest.TestCase):
    def test_default_num_agents_is_five(self):
        swarm = RealSwarmIntelligence()
        self.assertEqual(len(swarm.agents), 5)
        self.assertEqual(ids(swarm), ["agent_1", "agent_2", "agent_3", "agent_4", "agent_5"])

    def test_zero_keeps_empty_swarm_and_deliberate_still_fails(self):
        swarm = RealSwarmIntelligence(num_agents=0)
        self.assertEqual(swarm.agents, [])
        with self.assertRaisesRegex(ValueError, "at least one swarm agent"):
            swarm.deliberate({}, [])

    def test_one_and_two_keep_prefix_of_base_agents(self):
        one = RealSwarmIntelligence(num_agents=1)
        two = RealSwarmIntelligence(num_agents=2)
        self.assertEqual(ids(one), ["agent_1"])
        self.assertEqual(ids(two), ["agent_1", "agent_2"])
        decision = two.deliberate({}, [])
        self.assertEqual(decision.consensus_strength, 0.5)
        self.assertEqual(decision.diversity_score, 1.0)

    def test_values_above_five_keep_silent_cap(self):
        for num_agents in (6, 10):
            with self.subTest(num_agents=num_agents):
                swarm = RealSwarmIntelligence(num_agents=num_agents)
                self.assertEqual(len(swarm.agents), 5)
                self.assertEqual(
                    ids(swarm),
                    ["agent_1", "agent_2", "agent_3", "agent_4", "agent_5"],
                )

    def test_invalid_num_agents_is_rejected_at_construction(self):
        for bad in _BAD:
            with self.subTest(num_agents=repr(bad)):
                with self.assertRaises(ValueError) as raised:
                    RealSwarmIntelligence(num_agents=bad)
                self.assertEqual(str(raised.exception), _MESSAGE)

    def test_valid_instance_survives_pickle_roundtrip(self):
        swarm = RealSwarmIntelligence(num_agents=2)
        restored = pickle.loads(pickle.dumps(swarm))
        self.assertEqual(ids(restored), ["agent_1", "agent_2"])
        self.assertEqual(restored.get_statistics(), swarm.get_statistics())

    def test_int_subclass_two_still_constructs(self):
        class Count(int):
            pass

        swarm = RealSwarmIntelligence(num_agents=Count(2))
        self.assertEqual(ids(swarm), ["agent_1", "agent_2"])

    @settings(max_examples=20, deadline=None)
    @given(st.integers(min_value=0, max_value=8))
    def test_generated_non_negative_int_num_agents_constructs(self, num_agents):
        swarm = RealSwarmIntelligence(num_agents=num_agents)
        self.assertEqual(len(swarm.agents), min(num_agents, 5))

    @settings(max_examples=20, deadline=None)
    @given(st.integers(max_value=-1))
    def test_generated_negative_int_num_agents_is_rejected(self, num_agents):
        with self.assertRaises(ValueError) as raised:
            RealSwarmIntelligence(num_agents=num_agents)
        self.assertEqual(str(raised.exception), _MESSAGE)


if __name__ == "__main__":
    unittest.main()
