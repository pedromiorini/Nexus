"""Modelo observável de intenções e teoria da mente extraído do monólito.

A implementação preserva o comportamento existente; o monólito e o pacote
cognitivo reexportam os mesmos objetos públicos.
"""

from collections import defaultdict
from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional

from core.cognitivo.belief_tracker import BeliefTracker, MentalState


@dataclass
class Action:
    """Ação observada de um agente"""
    agent_id: str
    action_type: str  # "vote", "statement", "question", "proposal", etc.
    content: Any
    timestamp: float
    context: Dict[str, Any] = field(default_factory=dict)


class IntentionRecognizer:
    """
    Reconhece intenções a partir de ações observadas.

    Usa heurísticas baseadas em padrões de comportamento:
    - Sequência de ações → objetivo inferido
    - Tipo de voto/decisão → valor subjacente
    - Perguntas → busca de informação
    """

    def __init__(self):
        # Mapeamento: padrão de ação → intenção provável
        self.action_patterns = {
            "vote_approve": "support_proposal",
            "vote_reject": "oppose_proposal",
            "vote_modify": "improve_proposal",
            "ask_question": "gather_information",
            "make_statement": "share_knowledge",
            "propose_plan": "achieve_goal"
        }

        self.intention_history: Dict[str, List[str]] = defaultdict(list)

    def infer_intention(self, action: Action, mental_state: MentalState) -> List[str]:
        """
        Inferir intenções a partir de uma ação.

        Returns:
            Lista de intenções possíveis (ordenadas por probabilidade)
        """
        intentions = []

        # 1. Mapeamento direto de tipo de ação
        if action.action_type in self.action_patterns:
            primary_intention = self.action_patterns[action.action_type]
            intentions.append(primary_intention)

        # 2. Análise de contexto
        if action.action_type == "vote_approve":
            # Se aprovando, pode estar alinhado com valores conhecidos
            if "ethical_concern" in str(action.content).lower():
                intentions.append("uphold_ethics")
            elif "performance" in str(action.content).lower():
                intentions.append("optimize_performance")

        elif action.action_type == "vote_reject":
            # Se rejeitando, pode estar protegendo contra algo
            if "risk" in str(action.content).lower():
                intentions.append("avoid_risk")
            elif "violate" in str(action.content).lower():
                intentions.append("enforce_principles")

        # 3. Padrão histórico
        if action.agent_id in self.intention_history:
            recent = self.intention_history[action.agent_id][-3:]
            if len(recent) >= 2 and len(set(recent)) == 1:
                # Agente consistente em intenção
                intentions.insert(0, f"consistent_{recent[0]}")

        # 4. Registrar histórico
        if intentions:
            self.intention_history[action.agent_id].extend(intentions[:1])

        return intentions if intentions else ["unknown_intention"]


class RealTheoryOfMind:
    """
    POST10: Theory of Mind — REAL Mental State Modeling

    Modela estados mentais de outros agentes:
    - Crenças: O que cada agente acredita
    - Conhecimento: O que cada agente sabe
    - Intenções: O que cada agente quer alcançar
    - Perspectiva: Como cada agente vê o mundo

    Multiplica:
    • × POST3 (Swarm): Entende melhor cada agente do swarm
    • × POST2 (Reasoning): Raciocina sobre estados mentais
    • × POST5 (MCTS): Planeja considerando intenções de outros
    • × POST1 (Episodic): Lembra interações passadas com agentes

    Funcionalidades:
    - Intention Recognition: Infere objetivos de ações
    - Belief Tracking: Rastreia crenças ao longo do tempo
    - False Belief Detection: Detecta quando agente erra
    - Perspective Taking: Entende diferentes pontos de vista
    """

    def __init__(self, episodic_memory=None):
        self.episodic = episodic_memory

        # Componentes
        self.intention_recognizer = IntentionRecognizer()
        self.belief_tracker = BeliefTracker()

        # Histórico de interações
        self.action_history: List[Action] = []

        # Estatísticas
        self.total_inferences = 0
        self.false_beliefs_detected = 0
        self.agents_tracked = 0

        print("🧠 POST 10 - RealTheoryOfMind initialized (Mental state modeling active)")

    def observe_action(self, agent_id: str, action_type: str,
                      content: Any, context: Dict | None = None) -> Dict:
        """
        Observar ação de um agente e atualizar modelo mental.

        Args:
            agent_id: ID do agente observado
            action_type: Tipo de ação (vote, statement, etc)
            content: Conteúdo da ação
            context: Contexto adicional

        Returns:
            Dict com intenções inferidas e crenças atualizadas
        """
        # Criar objeto Action
        action = Action(
            agent_id=agent_id,
            action_type=action_type,
            content=content,
            timestamp=time.time(),
            context=context or {}
        )

        self.action_history.append(action)

        # Registrar agente se novo
        if agent_id not in self.belief_tracker.mental_states:
            self.belief_tracker.register_agent(agent_id)
            self.agents_tracked += 1

        # Obter estado mental atual
        mental_state = self.belief_tracker.mental_states[agent_id]

        # Inferir intenções
        intentions = self.intention_recognizer.infer_intention(action, mental_state)

        # Atualizar crenças baseado na ação
        self._update_beliefs_from_action(action, intentions)

        self.total_inferences += 1

        return {
            "agent_id": agent_id,
            "inferred_intentions": intentions,
            "updated_beliefs": list(mental_state.beliefs.keys()),
            "confidence": mental_state.confidence
        }

    def _update_beliefs_from_action(self, action: Action, intentions: List[str]):
        """Atualizar crenças do agente baseado em sua ação"""
        agent_id = action.agent_id

        # Inferir crenças a partir de tipo de ação
        if action.action_type == "vote_approve":
            # Agente que aprova provavelmente acredita que proposta é boa
            self.belief_tracker.update_belief(
                agent_id,
                "proposal_is_good",
                True,
                f"Agent approved proposal: {action.content}",
                confidence=0.7
            )

        elif action.action_type == "vote_reject":
            # Agente que rejeita provavelmente acredita em risco
            if "risk" in str(action.content).lower():
                self.belief_tracker.update_belief(
                    agent_id,
                    "perceives_risk",
                    True,
                    f"Agent rejected due to risk: {action.content}",
                    confidence=0.8
                )

        # Atualizar intenções no estado mental
        state = self.belief_tracker.mental_states[agent_id]
        state.intentions = intentions[:3]  # Manter top 3
        state.last_updated = time.time()

    def predict_behavior(self, agent_id: str, scenario: Dict) -> Dict:
        """
        Prever como agente se comportaria em dado cenário.

        Args:
            agent_id: ID do agente
            scenario: Descrição do cenário

        Returns:
            Predição de comportamento com confiança
        """
        if agent_id not in self.belief_tracker.mental_states:
            return {
                "prediction": "unknown",
                "confidence": 0.0,
                "reason": "Agent not tracked"
            }

        state = self.belief_tracker.mental_states[agent_id]

        # Usar crenças e intenções para prever
        prediction = "neutral"
        confidence = 0.5
        reason = "No strong beliefs"

        # Se agente tem histórico de rejeitar riscos
        if state.beliefs.get("perceives_risk", False):
            if "risk" in str(scenario).lower():
                prediction = "likely_reject"
                confidence = 0.8
                reason = "Agent historically risk-averse"

        # Se agente tem histórico de aprovar performance
        if state.beliefs.get("proposal_is_good", False):
            if "improve" in str(scenario).lower() or "optimize" in str(scenario).lower():
                prediction = "likely_approve"
                confidence = 0.75
                reason = "Agent values optimization"

        return {
            "agent_id": agent_id,
            "prediction": prediction,
            "confidence": confidence,
            "reason": reason,
            "based_on_beliefs": list(state.beliefs.keys())
        }

    def detect_false_beliefs(self) -> List[Dict]:
        """
        Detectar todos os false beliefs no sistema.

        Returns:
            Lista de false beliefs detectados
        """
        false_beliefs = []

        for agent_id in self.belief_tracker.mental_states:
            state = self.belief_tracker.mental_states[agent_id]

            for belief_key in state.beliefs:
                fb = self.belief_tracker.detect_false_belief(agent_id, belief_key)
                if fb:
                    false_beliefs.append(fb)
                    self.false_beliefs_detected += 1

        return false_beliefs

    def get_agent_model(self, agent_id: str) -> Optional[Dict]:
        """
        Obter modelo mental completo de um agente.

        Returns:
            Dict com todos os aspectos do modelo mental
        """
        if agent_id not in self.belief_tracker.mental_states:
            return None

        state = self.belief_tracker.mental_states[agent_id]

        return {
            "agent_id": agent_id,
            "beliefs": dict(state.beliefs),
            "knowledge": list(state.knowledge),
            "intentions": state.intentions,
            "perspective": self.belief_tracker.get_agent_perspective(agent_id),
            "confidence": state.confidence,
            "last_updated": state.last_updated,
            "action_count": len([a for a in self.action_history if a.agent_id == agent_id])
        }

    def compare_perspectives(self, agent_id_1: str, agent_id_2: str) -> Dict:
        """
        Comparar perspectivas de dois agentes.

        Returns:
            Dict com semelhanças e diferenças
        """
        model_1 = self.get_agent_model(agent_id_1)
        model_2 = self.get_agent_model(agent_id_2)

        if not model_1 or not model_2:
            return {"error": "One or both agents not tracked"}

        # Encontrar crenças em comum
        beliefs_1 = set(model_1["beliefs"].keys())
        beliefs_2 = set(model_2["beliefs"].keys())

        common_beliefs = beliefs_1 & beliefs_2
        unique_to_1 = beliefs_1 - beliefs_2
        unique_to_2 = beliefs_2 - beliefs_1

        # Calcular similaridade
        if beliefs_1 or beliefs_2:
            similarity = len(common_beliefs) / len(beliefs_1 | beliefs_2)
        else:
            similarity = 0.0

        return {
            "agent_1": agent_id_1,
            "agent_2": agent_id_2,
            "similarity": similarity,
            "common_beliefs": list(common_beliefs),
            "unique_to_agent_1": list(unique_to_1),
            "unique_to_agent_2": list(unique_to_2),
            "perspective_1": model_1["perspective"],
            "perspective_2": model_2["perspective"]
        }

    def get_statistics(self) -> Dict:
        """Estatísticas do Theory of Mind"""
        return {
            "agents_tracked": len(self.belief_tracker.mental_states),  # Real count
            "total_inferences": self.total_inferences,
            "false_beliefs_detected": self.false_beliefs_detected,
            "action_history_size": len(self.action_history),
            "total_beliefs": sum(len(s.beliefs) for s in self.belief_tracker.mental_states.values()),
            "avg_confidence": sum(s.confidence for s in self.belief_tracker.mental_states.values()) / max(1, len(self.belief_tracker.mental_states))
        }
