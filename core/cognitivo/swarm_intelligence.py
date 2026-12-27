"""POST 6 Swarm types and deliberation, extracted from the legacy core."""
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List

__all__ = [
    "VoteType",
    "AgentPerspective",
    "Vote",
    "SwarmDecision",
    "SwarmAgent",
    "RealSwarmIntelligence",
]

# NEXUS_EXTRACTED_CORE_MODULE

class VoteType(Enum):
    APPROVE = "approve"
    REJECT = "reject"
    MODIFY = "modify"
    ABSTAIN = "abstain"


class AgentPerspective(Enum):
    SKEPTICAL = "skeptical"
    OPTIMISTIC = "optimistic"
    SECURITY_FOCUSED = "security"
    ETHICS_FOCUSED = "ethics"
    NEUTRAL = "neutral"


@dataclass
class Vote:
    agent_id: str
    perspective: AgentPerspective
    vote_type: VoteType
    confidence: float
    reasoning: str


@dataclass
class SwarmDecision:
    final_decision: VoteType
    consensus_strength: float
    diversity_score: float
    votes: List[Vote]


class SwarmAgent:
    """Agente individual no enxame"""

    def __init__(self, agent_id: str, perspective: AgentPerspective, bias: float):
        self.agent_id = agent_id
        self.perspective = perspective
        self.bias = bias

    def vote(self, proposal: Dict, evidence: List[Dict]) -> Vote:
        """Votar em proposta"""
        # Score based on evidence quality
        if evidence:
            avg_sim = sum(e.get("similarity", 0.5) for e in evidence) / len(evidence)
            score = avg_sim
        else:
            score = 0.3
        # Combine with bias
        final_score = (score * 0.7) + (self.bias * 0.3)
        # Determine vote
        if final_score >= 0.7:
            vote_type = VoteType.APPROVE
            confidence = final_score
        elif final_score <= 0.3:
            vote_type = VoteType.REJECT
            confidence = 1.0 - final_score
        else:
            vote_type = VoteType.MODIFY
            confidence = 0.7
        return Vote(
            agent_id=self.agent_id,
            perspective=self.perspective,
            vote_type=vote_type,
            confidence=confidence,
            reasoning=f"{self.perspective.value} analysis",
        )


class RealSwarmIntelligence:
    """POST6: Swarm Intelligence - CONSOLIDADO"""

    def __init__(self, num_agents: int = 5):
        if isinstance(num_agents, bool) or not isinstance(num_agents, int) or num_agents < 0:
            raise ValueError("num_agents deve ser inteiro >= 0")
        self.agents = self._create_agents(num_agents)
        self.deliberations = 0
        self._consensus_total = 0.0
        self._diversity_total = 0.0

    def _create_agents(self, num: int) -> List[SwarmAgent]:
        base = [
            (AgentPerspective.SKEPTICAL, 0.3),
            (AgentPerspective.OPTIMISTIC, 0.7),
            (AgentPerspective.SECURITY_FOCUSED, 0.9),
            (AgentPerspective.ETHICS_FOCUSED, 0.8),
            (AgentPerspective.NEUTRAL, 0.5),
        ]
        return [
            SwarmAgent(f"agent_{i+1}", p, b)
            for i, (p, b) in enumerate(base[:num])
        ]

    def deliberate(self, proposal: Dict, evidence: List[Dict]) -> SwarmDecision:
        """Deliberar sobre proposta"""
        votes = [agent.vote(proposal, evidence) for agent in self.agents]
        if not votes:
            raise ValueError("deliberation requires at least one swarm agent")
        self.deliberations += 1
        # Calculate consensus
        vote_counts = {}
        for v in votes:
            vote_counts[v.vote_type] = vote_counts.get(v.vote_type, 0) + 1
        consensus = max(vote_counts.values()) / len(votes)
        # Calculate diversity
        diversity = len(set(v.perspective for v in votes)) / len(votes)
        self._consensus_total += consensus
        self._diversity_total += diversity
        # Final decision
        final = max(vote_counts, key=vote_counts.get)
        return SwarmDecision(
            final_decision=final,
            consensus_strength=consensus,
            diversity_score=diversity,
            votes=votes,
        )

    def get_statistics(self) -> Dict:
        deliberations = self.deliberations
        return {
            "total_deliberations": deliberations,
            "avg_consensus": self._consensus_total / deliberations if deliberations else 0.0,
            "avg_diversity": self._diversity_total / deliberations if deliberations else 0.0,
        }


# Keep facade aliases for legacy pickle globals; new pickles use this module.
for _public_class in (
    VoteType,
    AgentPerspective,
    Vote,
    SwarmDecision,
    SwarmAgent,
    RealSwarmIntelligence,
):
    _public_class.__module__ = __name__
del _public_class
