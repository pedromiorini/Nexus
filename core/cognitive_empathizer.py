# NEXUS_EXTRACTED_CORE_MODULE
"""Standalone cognitive perspective-taking helper."""
from typing import Any, Dict

__all__ = ("CognitiveEmpathizer",)


class CognitiveEmpathizer:
    """
    Empatia Cognitiva (perspective-taking).

    "Eu entendo como você se sente e por quê."
    Usa Theory of Mind para entender perspectiva do outro.
    """

    def __init__(self, theory_of_mind):
        self.tom = theory_of_mind

    def take_perspective(self, agent_id: str) -> Dict[str, Any]:
        """
        Adotar perspectiva de outro agente.

        Returns:
            Compreensão da perspectiva do agente
        """
        if not self.tom:
            return {}

        # Obter modelo mental do agente
        agent_model = self.tom.get_agent_model(agent_id)

        if not agent_model:
            return {}

        # Construir perspectiva
        perspective = {
            "beliefs": agent_model.get("beliefs", {}),
            "intentions": agent_model.get("intentions", []),
            "knowledge": agent_model.get("knowledge", set()),
            "perspective_summary": agent_model.get("perspective", "")
        }

        # Avaliar accuracy (baseado em confiança do ToM)
        accuracy = agent_model.get("confidence", 0.5)

        return {
            "perspective": perspective,
            "accuracy": accuracy,
            "understood": True
        }

    def simulate_agent_thinking(self, agent_id: str, situation: str) -> str:
        """
        Simular como agente pensa sobre situação.

        "Se eu fosse X, eu pensaria..."
        """
        perspective_data = self.take_perspective(agent_id)

        if not perspective_data.get("understood"):
            return f"I'm not sure how {agent_id} would think about this"

        perspective = perspective_data["perspective"]
        beliefs = perspective.get("beliefs", {})

        # Simular pensamento
        if beliefs:
            main_belief = list(beliefs.keys())[0] if beliefs else "nothing specific"
            thinking = f"If I were {agent_id}, given my belief that {main_belief}, I would think: {situation} is relevant to my goals"
        else:
            thinking = f"If I were {agent_id}, I would consider how {situation} relates to my intentions"

        return thinking
