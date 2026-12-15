"""Contract for extracting POST 6 Swarm types behind the legacy facade."""
import base64
import importlib
import inspect
import pickle
from pathlib import Path
import subprocess
import sys
import unittest

from core import constitutional_brain as legacy
import core.cognitivo.swarm_intelligence as extracted


PUBLIC_NAMES = (
    "VoteType",
    "AgentPerspective",
    "Vote",
    "SwarmDecision",
    "SwarmAgent",
    "RealSwarmIntelligence",
)

# Protocol 4 payloads captured from the unextracted implementation at
# f63dad919f9c29cc2ed571cf4f5a845cfe61597a. Their globals use the old facade.
LEGACY_PICKLES = {
    "VoteType": "gASVOAAAAAAAAACMGWNvcmUuY29uc3RpdHV0aW9uYWxfYnJhaW6UjAhWb3RlVHlwZZSTlIwHYXBwcm92ZZSFlFKULg==",
    "AgentPerspective": "gASVPwAAAAAAAACMGWNvcmUuY29uc3RpdHV0aW9uYWxfYnJhaW6UjBBBZ2VudFBlcnNwZWN0aXZllJOUjAZldGhpY3OUhZRSlC4=",
    "Vote": "gASV1wAAAAAAAACMGWNvcmUuY29uc3RpdHV0aW9uYWxfYnJhaW6UjARWb3RllJOUKYGUfZQojAhhZ2VudF9pZJSMDGxlZ2FjeS1hZ2VudJSMC3BlcnNwZWN0aXZllGgAjBBBZ2VudFBlcnNwZWN0aXZllJOUjAZldGhpY3OUhZRSlIwJdm90ZV90eXBllGgAjAhWb3RlVHlwZZSTlIwHYXBwcm92ZZSFlFKUjApjb25maWRlbmNllEc/6ZmZmZmZmowJcmVhc29uaW5nlIwPZXRoaWNzIGFuYWx5c2lzlHViLg==",
    "SwarmDecision": "gASVSgEAAAAAAACMGWNvcmUuY29uc3RpdHV0aW9uYWxfYnJhaW6UjA1Td2FybURlY2lzaW9ulJOUKYGUfZQojA5maW5hbF9kZWNpc2lvbpRoAIwIVm90ZVR5cGWUk5SMB2FwcHJvdmWUhZRSlIwSY29uc2Vuc3VzX3N0cmVuZ3RolEc/6AAAAAAAAIwPZGl2ZXJzaXR5X3Njb3JllEc/4zMzMzMzM4wFdm90ZXOUXZRoAIwEVm90ZZSTlCmBlH2UKIwIYWdlbnRfaWSUjAxsZWdhY3ktYWdlbnSUjAtwZXJzcGVjdGl2ZZRoAIwQQWdlbnRQZXJzcGVjdGl2ZZSTlIwGZXRoaWNzlIWUUpSMCXZvdGVfdHlwZZRoCowKY29uZmlkZW5jZZRHP+mZmZmZmZqMCXJlYXNvbmluZ5SMD2V0aGljcyBhbmFseXNpc5R1YmF1Yi4=",
    "SwarmAgent": "gASVkAAAAAAAAACMGWNvcmUuY29uc3RpdHV0aW9uYWxfYnJhaW6UjApTd2FybUFnZW50lJOUKYGUfZQojAhhZ2VudF9pZJSMDGxlZ2FjeS1hZ2VudJSMC3BlcnNwZWN0aXZllGgAjBBBZ2VudFBlcnNwZWN0aXZllJOUjAZldGhpY3OUhZRSlIwEYmlhc5RHP+mZmZmZmZp1Yi4=",
    "RealSwarmIntelligence": "gASVPwEAAAAAAACMGWNvcmUuY29uc3RpdHV0aW9uYWxfYnJhaW6UjBVSZWFsU3dhcm1JbnRlbGxpZ2VuY2WUk5QpgZR9lCiMBmFnZW50c5RdlChoAIwKU3dhcm1BZ2VudJSTlCmBlH2UKIwIYWdlbnRfaWSUjAdhZ2VudF8xlIwLcGVyc3BlY3RpdmWUaACMEEFnZW50UGVyc3BlY3RpdmWUk5SMCXNrZXB0aWNhbJSFlFKUjARiaWFzlEc/0zMzMzMzM3ViaAgpgZR9lChoC4wHYWdlbnRfMpRoDWgPjApvcHRpbWlzdGljlIWUUpRoE0c/5mZmZmZmZnViZYwNZGVsaWJlcmF0aW9uc5RLAIwQX2NvbnNlbnN1c190b3RhbJRHAAAAAAAAAACMEF9kaXZlcnNpdHlfdG90YWyURwAAAAAAAAAAdWIu",
}


class SwarmIntelligenceExtractionContractTests(unittest.TestCase):
    def test_facade_and_lazy_package_reexport_identical_public_objects(self):
        package = importlib.import_module("core.cognitivo")
        self.assertEqual(set(extracted.__all__), set(PUBLIC_NAMES))
        self.assertTrue(set(PUBLIC_NAMES).issubset(package.__all__))

        for name in PUBLIC_NAMES:
            with self.subTest(name=name):
                value = getattr(extracted, name)
                self.assertIs(value, getattr(legacy, name))
                self.assertIs(value, getattr(package, name))
                self.assertEqual(value.__module__, extracted.__name__)
                self.assertIs(inspect.getmodule(value), extracted)

    def test_new_pickles_use_extracted_path_and_round_trip_public_values(self):
        values = (
            extracted.VoteType.APPROVE,
            extracted.AgentPerspective.ETHICS_FOCUSED,
            extracted.Vote(
                "agent-1", extracted.AgentPerspective.ETHICS_FOCUSED,
                extracted.VoteType.APPROVE, 0.8, "ethics analysis",
            ),
            extracted.SwarmDecision(
                extracted.VoteType.APPROVE, 0.75, 0.6,
                [extracted.Vote(
                    "agent-1", extracted.AgentPerspective.ETHICS_FOCUSED,
                    extracted.VoteType.APPROVE, 0.8, "ethics analysis",
                )],
            ),
            extracted.SwarmAgent(
                "agent-1", extracted.AgentPerspective.ETHICS_FOCUSED, 0.8
            ),
            extracted.RealSwarmIntelligence(num_agents=2),
        )
        for value in values:
            with self.subTest(class_name=type(value).__name__):
                payload = pickle.dumps(value, protocol=4)
                self.assertIn(extracted.__name__.encode(), payload)
                restored = pickle.loads(payload)
                self.assertIs(type(restored), type(value))
                if isinstance(value, (extracted.VoteType, extracted.AgentPerspective,
                                      extracted.Vote, extracted.SwarmDecision)):
                    self.assertEqual(restored, value)
                elif isinstance(value, extracted.SwarmAgent):
                    self.assertEqual(restored.__dict__, value.__dict__)
                else:
                    self.assertEqual(restored.get_statistics(), value.get_statistics())
                    self.assertEqual(
                        [(a.agent_id, a.perspective, a.bias) for a in restored.agents],
                        [(a.agent_id, a.perspective, a.bias) for a in value.agents],
                    )

    def test_pre_extraction_pickles_still_load_and_round_trip(self):
        expected_types = {
            name: getattr(extracted, name) for name in PUBLIC_NAMES
        }
        for name, encoded in LEGACY_PICKLES.items():
            with self.subTest(name=name):
                payload = base64.b64decode(encoded)
                self.assertIn(b"core.constitutional_brain", payload)
                value = pickle.loads(payload)
                self.assertIs(type(value), expected_types[name])
                restored = pickle.loads(pickle.dumps(value, protocol=4))
                self.assertIs(type(restored), expected_types[name])

        vote = pickle.loads(base64.b64decode(LEGACY_PICKLES["Vote"]))
        self.assertEqual(vote.reasoning, "ethics analysis")
        self.assertFalse(hasattr(vote, "justification"))

    def test_extracted_module_imports_before_facade_and_loads_old_pickle(self):
        encoded = LEGACY_PICKLES["Vote"]
        script = (
            "import base64, inspect, pickle, sys\n"
            "import core.cognitivo.swarm_intelligence as extracted\n"
            "assert 'core.constitutional_brain' not in sys.modules\n"
            "for name in " + repr(PUBLIC_NAMES) + ":\n"
            "    value = getattr(extracted, name)\n"
            "    assert value.__module__ == extracted.__name__\n"
            "    assert inspect.getmodule(value) is extracted\n"
            f"value = pickle.loads(base64.b64decode({encoded!r}))\n"
            "import core.constitutional_brain as legacy\n"
            "assert extracted.Vote is legacy.Vote\n"
            "assert type(value) is extracted.Vote\n"
            "assert value.reasoning == 'ethics analysis'\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=Path(__file__).resolve().parent,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_vote_schema_and_existing_deliberation_behavior_remain_compatible(self):
        self.assertEqual(
            list(inspect.signature(extracted.RealSwarmIntelligence).parameters),
            ["num_agents"],
        )
        self.assertEqual(
            inspect.signature(extracted.RealSwarmIntelligence)
            .parameters["num_agents"].default,
            5,
        )
        self.assertEqual(
            list(inspect.signature(extracted.Vote).parameters),
            ["agent_id", "perspective", "vote_type", "confidence", "reasoning"],
        )

        agent = extracted.SwarmAgent(
            "agent_1", extracted.AgentPerspective.SKEPTICAL, 0.3
        )
        vote = agent.vote({}, [{"similarity": 0.9}])
        self.assertEqual(vote.vote_type, extracted.VoteType.APPROVE)
        self.assertAlmostEqual(vote.confidence, 0.72)
        self.assertEqual(vote.reasoning, "skeptical analysis")

        swarm = extracted.RealSwarmIntelligence(num_agents=2)
        decision = swarm.deliberate({}, [])
        self.assertEqual(decision.final_decision, extracted.VoteType.REJECT)
        self.assertEqual(decision.consensus_strength, 0.5)
        self.assertEqual(decision.diversity_score, 1.0)
        self.assertEqual(swarm.get_statistics(), {
            "total_deliberations": 1,
            "avg_consensus": 0.5,
            "avg_diversity": 1.0,
        })


if __name__ == "__main__":
    unittest.main()
