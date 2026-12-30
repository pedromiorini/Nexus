"""Estado mental e rastreamento de crenças extraídos do monólito.

Extração strangler: a implementação mantém a semântica existente;
core.constitutional_brain reexporta os mesmos objetos públicos.
"""

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set

@dataclass
class MentalState:
    """Estado mental de um agente"""
    agent_id: str
    beliefs: Dict[str, Any]  # O que o agente acredita ser verdade
    knowledge: Set[str]      # O que o agente sabe (informação confirmada)
    intentions: List[str]    # Objetivos/intenções inferidas
    perspective: str         # Ponto de vista do agente
    confidence: float        # Confiança na modelagem (0-1)
    last_updated: float

    def __post_init__(self):
        if self.last_updated == 0:
            self.last_updated = time.time()


@dataclass
class BeliefUpdate:
    """Atualização de crença sobre um agente"""
    agent_id: str
    belief_key: str
    old_value: Any
    new_value: Any
    reason: str  # Por que a crença mudou
    confidence: float
    timestamp: float

class BeliefTracker:
    """
    Rastreia crenças de cada agente ao longo do tempo.

    Funcionalidades:
    - Atualizar crenças baseado em ações
    - Detectar false beliefs (crença ≠ realidade)
    - Rastrear evolução de crenças
    """

    def __init__(self):
        self.mental_states: Dict[str, MentalState] = {}
        self.ground_truth: Dict[str, Any] = {}  # Verdade objetiva conhecida pelo sistema
        self.belief_updates: List[BeliefUpdate] = []

    def register_agent(self, agent_id: str, initial_knowledge: Set[str] | None = None):
        """Registrar um novo agente para tracking"""
        if agent_id not in self.mental_states:
            self.mental_states[agent_id] = MentalState(
                agent_id=agent_id,
                beliefs={},
                knowledge=initial_knowledge or set(),
                intentions=[],
                perspective="",
                confidence=0.5,
                last_updated=time.time()
            )

    def update_belief(self, agent_id: str, belief_key: str,
                     value: Any, reason: str, confidence: float = 0.7):
        """
        Atualizar crença de um agente.

        Args:
            agent_id: ID do agente
            belief_key: Chave da crença (ex: "security_is_priority")
            value: Valor da crença
            reason: Por que essa crença foi inferida
            confidence: Confiança na inferência
        """
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("confidence deve ser um número finito em [0, 1]")
        if not math.isfinite(confidence) or confidence < 0 or confidence > 1:
            raise ValueError("confidence deve ser um número finito em [0, 1]")
        if agent_id not in self.mental_states:
            self.register_agent(agent_id)

        state = self.mental_states[agent_id]
        old_value = state.beliefs.get(belief_key, None)
        state.beliefs[belief_key] = value
        state.confidence = (state.confidence + confidence) / 2  # Média móvel
        state.last_updated = time.time()

        self.belief_updates.append(BeliefUpdate(
            agent_id=agent_id,
            belief_key=belief_key,
            old_value=old_value,
            new_value=value,
            reason=reason,
            confidence=confidence,
            timestamp=time.time()
        ))

    def detect_false_belief(self, agent_id: str, belief_key: str) -> Optional[Dict]:
        """
        Detectar se agente tem false belief (crença ≠ realidade).

        Returns:
            Dict com detalhes se false belief detectado, None caso contrário
        """
        if agent_id not in self.mental_states:
            return None

        state = self.mental_states[agent_id]
        if belief_key not in state.beliefs:
            return None

        agent_belief = state.beliefs[belief_key]
        ground_truth = self.ground_truth.get(belief_key, None)

        if ground_truth is not None and agent_belief != ground_truth:
            return {
                "agent_id": agent_id,
                "belief_key": belief_key,
                "believed": agent_belief,
                "actual": ground_truth,
                "discrepancy": "false_belief"
            }

        return None

    def get_agent_perspective(self, agent_id: str) -> str:
        """Obter perspectiva geral do agente (resumo de crenças)"""
        if agent_id not in self.mental_states:
            return "Unknown perspective"

        state = self.mental_states[agent_id]

        # Sintetizar perspectiva a partir de crenças
        if not state.beliefs:
            return "No beliefs tracked yet"

        # Identificar crenças dominantes
        priority_beliefs = []
        for key, value in state.beliefs.items():
            if "priority" in key or "important" in key:
                priority_beliefs.append(f"{key}={value}")

        if priority_beliefs:
            return f"Focuses on: {', '.join(priority_beliefs[:3])}"
        else:
            return f"Holds {len(state.beliefs)} beliefs"

    def set_ground_truth(self, key: str, value: Any):
        """Definir verdade objetiva (para detectar false beliefs)"""
        self.ground_truth[key] = value
