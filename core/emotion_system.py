"""Sistema emocional heurístico (POST 19), extraído da fachada constitucional."""

# NEXUS_EXTRACTED_CORE_MODULE

import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

__all__ = (
    "EmotionType",
    "EmotionalState",
    "EmotionalTrigger",
    "EmotionTransition",
    "EmotionRecognizer",
    "EmotionPredictor",
    "RealEmotionSystem",
)

class EmotionType(Enum):
    """8 emoções básicas (Plutchik's Wheel)"""
    JOY = "joy"
    TRUST = "trust"
    FEAR = "fear"
    SURPRISE = "surprise"
    SADNESS = "sadness"
    DISGUST = "disgust"
    ANGER = "anger"
    ANTICIPATION = "anticipation"


@dataclass
class EmotionalState:
    """
    Estado emocional completo de um agente.

    Usa dois modelos:
    1. PAD (Pleasure-Arousal-Dominance): Espaço 3D contínuo
    2. Discrete Emotions: 8 emoções básicas de Plutchik
    """
    agent_id: str

    # PAD Model (valores -1.0 a 1.0)
    pleasure: float      # Prazer/Desprazer
    arousal: float       # Ativação/Desativação
    dominance: float     # Domínio/Submissão

    # Discrete emotions (intensidades 0.0 a 1.0)
    emotions: Dict[EmotionType, float]

    # Metadata
    primary_emotion: EmotionType  # Emoção dominante
    intensity: float              # Intensidade geral (0-1)
    stability: float              # Estabilidade emocional (0-1)
    last_updated: float

    def __post_init__(self):
        if self.last_updated == 0:
            self.last_updated = time.time()


@dataclass
class EmotionalTrigger:
    """Evento que desencadeia mudança emocional"""
    event_type: str          # "success", "failure", "threat", "reward", etc.
    intensity: float         # Intensidade do evento (0-1)
    valence: float          # Valência: positivo (+1) ou negativo (-1)
    agent_id: str
    context: Dict[str, Any]
    timestamp: float


@dataclass
class EmotionTransition:
    """Transição de um estado emocional para outro"""
    agent_id: str
    from_emotion: EmotionType
    to_emotion: EmotionType
    trigger: str
    confidence: float
    timestamp: float


class EmotionRecognizer:
    """
    Reconhece emoções a partir de ações e contexto.

    Usa heurísticas baseadas em:
    - OCC Theory (goal-relevance, desirability)
    - Appraisal Theory (avaliação cognitiva)
    - Comportamento observado
    """

    def __init__(self):
        # Mapeamento: ação → emoção provável
        self.action_emotion_map = {
            "vote_approve": (EmotionType.JOY, 0.6),
            "vote_reject": (EmotionType.ANGER, 0.5),
            "ask_question": (EmotionType.ANTICIPATION, 0.4),
            "make_statement": (EmotionType.TRUST, 0.3),
            "propose_plan": (EmotionType.ANTICIPATION, 0.7),
            "celebrate": (EmotionType.JOY, 0.9),
            "warn": (EmotionType.FEAR, 0.7),
            "criticize": (EmotionType.DISGUST, 0.6)
        }

        # Palavras-chave → emoção
        self.keyword_emotion_map = {
            "happy": EmotionType.JOY,
            "excited": EmotionType.JOY,
            "worried": EmotionType.FEAR,
            "scared": EmotionType.FEAR,
            "angry": EmotionType.ANGER,
            "frustrated": EmotionType.ANGER,
            "sad": EmotionType.SADNESS,
            "disappointed": EmotionType.SADNESS,
            "surprised": EmotionType.SURPRISE,
            "shocked": EmotionType.SURPRISE,
            "trust": EmotionType.TRUST,
            "confident": EmotionType.TRUST
        }

    def recognize_from_action(self, action_type: str, content: str,
                              context: Dict[str, Any]) -> Dict[EmotionType, float]:
        """
        Reconhecer emoções a partir de uma ação.

        Returns:
            Dict mapping emotions to intensities (0-1)
        """
        emotions = defaultdict(float)

        # 1. Mapeamento direto de ação
        if action_type in self.action_emotion_map:
            emotion, intensity = self.action_emotion_map[action_type]
            emotions[emotion] = max(emotions[emotion], intensity)

        # 2. Análise de conteúdo (keywords)
        content_lower = str(content).lower()
        for keyword, emotion in self.keyword_emotion_map.items():
            if keyword in content_lower:
                emotions[emotion] = max(emotions[emotion], 0.6)

        # 3. Contexto (success/failure)
        if context.get("success", False):
            emotions[EmotionType.JOY] = max(emotions[EmotionType.JOY], 0.7)
        elif context.get("failure", False):
            emotions[EmotionType.SADNESS] = max(emotions[EmotionType.SADNESS], 0.6)

        if context.get("threat", False):
            emotions[EmotionType.FEAR] = max(emotions[EmotionType.FEAR], 0.8)

        if context.get("unexpected", False):
            emotions[EmotionType.SURPRISE] = max(emotions[EmotionType.SURPRISE], 0.7)

        return dict(emotions)

    def emotions_to_pad(self, emotions: Dict[EmotionType, float]) -> tuple:
        """
        Converter emoções discretas para PAD (Pleasure-Arousal-Dominance).

        Baseado em mapeamento empírico de Mehrabian.
        """
        # Mapeamento emoção → PAD
        emotion_pad_map = {
            EmotionType.JOY: (0.8, 0.4, 0.5),
            EmotionType.TRUST: (0.5, 0.0, 0.5),
            EmotionType.FEAR: (-0.6, 0.6, -0.5),
            EmotionType.SURPRISE: (0.0, 0.8, 0.0),
            EmotionType.SADNESS: (-0.7, -0.4, -0.3),
            EmotionType.DISGUST: (-0.6, 0.2, 0.3),
            EmotionType.ANGER: (-0.5, 0.7, 0.5),
            EmotionType.ANTICIPATION: (0.3, 0.5, 0.2)
        }

        if not emotions:
            return (0.0, 0.0, 0.0)

        # Média ponderada
        total_intensity = sum(emotions.values())
        if total_intensity == 0:
            return (0.0, 0.0, 0.0)

        pleasure = sum(
            emotion_pad_map[emotion][0] * intensity
            for emotion, intensity in emotions.items()
        ) / total_intensity

        arousal = sum(
            emotion_pad_map[emotion][1] * intensity
            for emotion, intensity in emotions.items()
        ) / total_intensity

        dominance = sum(
            emotion_pad_map[emotion][2] * intensity
            for emotion, intensity in emotions.items()
        ) / total_intensity

        return (pleasure, arousal, dominance)


class EmotionPredictor:
    """
    Prevê mudanças emocionais baseado em eventos e contexto.

    Usa:
    - Appraisal Theory (avaliação cognitiva)
    - Temporal dynamics (decay, momentum)
    - Social influence (contágio emocional)
    """

    def __init__(self):
        # Taxa de decay emocional (quanto diminui por segundo)
        self.decay_rate = 0.1

        # Transições emocionais comuns
        self.transition_probabilities = {
            (EmotionType.FEAR, EmotionType.ANGER): 0.6,
            (EmotionType.ANGER, EmotionType.SADNESS): 0.4,
            (EmotionType.SURPRISE, EmotionType.JOY): 0.5,
            (EmotionType.SURPRISE, EmotionType.FEAR): 0.4,
            (EmotionType.SADNESS, EmotionType.ANGER): 0.3,
            (EmotionType.JOY, EmotionType.TRUST): 0.7
        }

    def predict_next_state(self, current_state: EmotionalState,
                          trigger: Optional[EmotionalTrigger] = None,
                          time_elapsed: float = 1.0) -> EmotionalState:
        """
        Prever próximo estado emocional.

        Args:
            current_state: Estado atual
            trigger: Evento desencadeador (opcional)
            time_elapsed: Tempo desde último update (segundos)

        Returns:
            Novo estado emocional previsto
        """
        # Copiar estado atual
        new_emotions = dict(current_state.emotions)
        new_pleasure = current_state.pleasure
        new_arousal = current_state.arousal
        new_dominance = current_state.dominance

        # 1. Aplicar decay temporal (emoções diminuem com o tempo)
        decay_factor = math.exp(-self.decay_rate * time_elapsed)
        for emotion in new_emotions:
            new_emotions[emotion] *= decay_factor

        # Retornar para neutro
        new_pleasure *= decay_factor
        new_arousal *= decay_factor
        new_dominance *= decay_factor

        # 2. Aplicar trigger se houver
        if trigger:
            # Aumentar emoções relacionadas ao trigger
            if trigger.event_type == "success":
                new_emotions[EmotionType.JOY] = min(1.0, new_emotions.get(EmotionType.JOY, 0) + 0.5 * trigger.intensity)
            elif trigger.event_type == "failure":
                new_emotions[EmotionType.SADNESS] = min(1.0, new_emotions.get(EmotionType.SADNESS, 0) + 0.4 * trigger.intensity)
            elif trigger.event_type == "threat":
                new_emotions[EmotionType.FEAR] = min(1.0, new_emotions.get(EmotionType.FEAR, 0) + 0.6 * trigger.intensity)
            elif trigger.event_type == "reward":
                new_emotions[EmotionType.JOY] = min(1.0, new_emotions.get(EmotionType.JOY, 0) + 0.6 * trigger.intensity)

            # Atualizar PAD baseado na valência do trigger
            new_pleasure = max(-1.0, min(1.0, new_pleasure + trigger.valence * 0.3))
            new_arousal = max(-1.0, min(1.0, new_arousal + trigger.intensity * 0.4))

        # 3. Determinar emoção primária
        if new_emotions:
            primary_emotion = max(new_emotions.items(), key=lambda x: x[1])[0]
            intensity = max(new_emotions.values())
        else:
            primary_emotion = EmotionType.TRUST  # Neutro
            intensity = 0.0

        # 4. Calcular estabilidade (menos mudança = mais estável)
        emotion_diff = sum(
            abs(new_emotions.get(e, 0) - current_state.emotions.get(e, 0))
            for e in EmotionType
        )
        stability = 1.0 - min(1.0, emotion_diff / 2.0)

        return EmotionalState(
            agent_id=current_state.agent_id,
            pleasure=new_pleasure,
            arousal=new_arousal,
            dominance=new_dominance,
            emotions=new_emotions,
            primary_emotion=primary_emotion,
            intensity=intensity,
            stability=stability,
            last_updated=time.time()
        )

    def predict_transition(self, from_emotion: EmotionType,
                          context: Dict[str, Any]) -> List[tuple]:
        """
        Prever transições emocionais possíveis.

        Returns:
            Lista de (to_emotion, probability)
        """
        transitions = []

        for (from_e, to_e), prob in self.transition_probabilities.items():
            if from_e == from_emotion:
                transitions.append((to_e, prob))

        return sorted(transitions, key=lambda x: x[1], reverse=True)


class RealEmotionSystem:
    """
    POST19: Emotion System — REAL Affective Computing

    Modela estados emocionais de agentes:
    - PAD Model: Pleasure-Arousal-Dominance (espaço contínuo)
    - Discrete Emotions: 8 emoções básicas de Plutchik
    - Emotion Recognition: Infere de ações/contexto
    - Emotion Prediction: Prevê mudanças

    Multiplica:
    • × POST10 (ToM): Estados emocionais complementam estados mentais
    • × POST3 (Swarm): Agentes com emoções → deliberação emocional
    • × POST2 (Reasoning): Raciocínio considera estados emocionais
    • × POST5 (MCTS): Planejamento considera impacto emocional

    Baseado em:
    - Plutchik's Wheel of Emotions
    - PAD Model (Mehrabian)
    - OCC Theory (appraisal)
    - Appraisal Theory
    """

    def __init__(self, theory_of_mind=None):
        self.tom = theory_of_mind

        # Componentes
        self.recognizer = EmotionRecognizer()
        self.predictor = EmotionPredictor()

        # Estados emocionais de agentes
        self.emotional_states: Dict[str, EmotionalState] = {}

        # Histórico - FIXED v3.65: Use deque to prevent memory leak
        self.emotion_history = deque(maxlen=1000)
        self.transition_history = deque(maxlen=1000)

        # Estatísticas
        self.total_recognitions = 0
        self.total_predictions = 0
        self.total_transitions = 0

        print("💖 POST 19 - RealEmotionSystem initialized (Affective computing active)")

    def register_agent(self, agent_id: str, initial_emotion: EmotionType = EmotionType.TRUST):
        """Registrar agente com estado emocional inicial neutro"""
        if agent_id not in self.emotional_states:
            initial_emotions = {e: 0.0 for e in EmotionType}
            initial_emotions[initial_emotion] = 0.5

            self.emotional_states[agent_id] = EmotionalState(
                agent_id=agent_id,
                pleasure=0.0,
                arousal=0.0,
                dominance=0.0,
                emotions=initial_emotions,
                primary_emotion=initial_emotion,
                intensity=0.5,
                stability=1.0,
                last_updated=time.time()
            )

    def recognize_emotion(self, agent_id: str, action_type: str,
                         content: str, context: Dict[str, Any]) -> EmotionalState:
        """
        Reconhecer emoção de um agente a partir de ação.

        Returns:
            Novo estado emocional
        """
        if agent_id not in self.emotional_states:
            self.register_agent(agent_id)

        # Reconhecer emoções da ação
        recognized_emotions = self.recognizer.recognize_from_action(
            action_type, content, context
        )

        if not recognized_emotions:
            # Sem emoções reconhecidas, retornar estado atual
            return self.emotional_states[agent_id]

        # Converter para PAD
        pleasure, arousal, dominance = self.recognizer.emotions_to_pad(recognized_emotions)

        # Determinar emoção primária
        primary_emotion = max(recognized_emotions.items(), key=lambda x: x[1])[0]
        intensity = max(recognized_emotions.values())

        # Criar novo estado
        current_state = self.emotional_states[agent_id]

        # Misturar com estado anterior (momentum)
        alpha = 0.7  # Peso para nova emoção

        new_emotions = {}
        for emotion in EmotionType:
            old_val = current_state.emotions.get(emotion, 0.0)
            new_val = recognized_emotions.get(emotion, 0.0)
            new_emotions[emotion] = alpha * new_val + (1 - alpha) * old_val

        new_state = EmotionalState(
            agent_id=agent_id,
            pleasure=alpha * pleasure + (1 - alpha) * current_state.pleasure,
            arousal=alpha * arousal + (1 - alpha) * current_state.arousal,
            dominance=alpha * dominance + (1 - alpha) * current_state.dominance,
            emotions=new_emotions,
            primary_emotion=primary_emotion,
            intensity=intensity,
            stability=0.8,  # Mudança = menos estável
            last_updated=time.time()
        )

        # Registrar transição se mudou emoção primária
        if current_state.primary_emotion != primary_emotion:
            self.transition_history.append(EmotionTransition(
                agent_id=agent_id,
                from_emotion=current_state.primary_emotion,
                to_emotion=primary_emotion,
                trigger=action_type,
                confidence=intensity,
                timestamp=time.time()
            ))
            self.total_transitions += 1

        # Atualizar estado
        self.emotional_states[agent_id] = new_state
        self.emotion_history.append(new_state)
        self.total_recognitions += 1

        return new_state

    def predict_emotion(self, agent_id: str, trigger: Optional[EmotionalTrigger] = None) -> EmotionalState:
        """
        Prever próximo estado emocional de um agente.

        Args:
            agent_id: ID do agente
            trigger: Evento desencadeador (opcional)

        Returns:
            Estado emocional previsto
        """
        if agent_id not in self.emotional_states:
            self.register_agent(agent_id)

        current_state = self.emotional_states[agent_id]

        # Calcular tempo decorrido
        time_elapsed = time.time() - current_state.last_updated

        # Prever próximo estado
        predicted_state = self.predictor.predict_next_state(
            current_state, trigger, time_elapsed
        )

        self.total_predictions += 1

        return predicted_state

    def apply_trigger(self, agent_id: str, event_type: str,
                     intensity: float, valence: float, context: Dict | None = None):
        """
        Aplicar um trigger emocional a um agente.

        Args:
            agent_id: ID do agente
            event_type: Tipo do evento ("success", "failure", "threat", etc.)
            intensity: Intensidade (0-1)
            valence: Valência (-1 = negativo, +1 = positivo)
            context: Contexto adicional
        """
        trigger = EmotionalTrigger(
            event_type=event_type,
            intensity=intensity,
            valence=valence,
            agent_id=agent_id,
            context=context or {},
            timestamp=time.time()
        )

        # Prever e aplicar novo estado
        new_state = self.predict_emotion(agent_id, trigger)
        self.emotional_states[agent_id] = new_state

    def get_emotional_state(self, agent_id: str) -> Optional[EmotionalState]:
        """Obter estado emocional atual de um agente"""
        return self.emotional_states.get(agent_id)

    def get_emotional_distance(self, agent_id_1: str, agent_id_2: str) -> float:
        """
        Calcular distância emocional entre dois agentes.

        Uses PAD space for distance calculation.

        Returns:
            Distância euclidiana (0 = idênticos, ~2.45 = opostos)
        """
        state1 = self.emotional_states.get(agent_id_1)
        state2 = self.emotional_states.get(agent_id_2)

        if not state1 or not state2:
            return 0.0

        # Distância euclidiana em espaço PAD
        dist = math.sqrt(
            (state1.pleasure - state2.pleasure) ** 2 +
            (state1.arousal - state2.arousal) ** 2 +
            (state1.dominance - state2.dominance) ** 2
        )

        return dist

    def get_emotional_contagion(self, agent_id: str, nearby_agents: List[str]) -> EmotionalState:
        """
        Calcular contágio emocional de agentes próximos.

        Emoções são contagiosas - agentes influenciam uns aos outros.

        Returns:
            Estado emocional influenciado por contágio
        """
        if agent_id not in self.emotional_states:
            self.register_agent(agent_id)

        current_state = self.emotional_states[agent_id]

        if not nearby_agents:
            return current_state

        # Coletar estados dos outros
        nearby_states = [
            self.emotional_states[aid]
            for aid in nearby_agents
            if aid in self.emotional_states and aid != agent_id
        ]

        if not nearby_states:
            return current_state

        # Contágio = média ponderada (70% self, 30% others)
        alpha = 0.7
        beta = 0.3 / len(nearby_states)

        new_pleasure = alpha * current_state.pleasure + beta * sum(s.pleasure for s in nearby_states)
        new_arousal = alpha * current_state.arousal + beta * sum(s.arousal for s in nearby_states)
        new_dominance = alpha * current_state.dominance + beta * sum(s.dominance for s in nearby_states)

        # Emojões discretas também sofrem contágio
        new_emotions = {}
        for emotion in EmotionType:
            self_val = current_state.emotions.get(emotion, 0.0)
            others_avg = sum(s.emotions.get(emotion, 0.0) for s in nearby_states) / len(nearby_states)
            new_emotions[emotion] = alpha * self_val + beta * len(nearby_states) * others_avg

        # Determinar nova emoção primária
        primary_emotion = max(new_emotions.items(), key=lambda x: x[1])[0]
        intensity = max(new_emotions.values())

        return EmotionalState(
            agent_id=agent_id,
            pleasure=new_pleasure,
            arousal=new_arousal,
            dominance=new_dominance,
            emotions=new_emotions,
            primary_emotion=primary_emotion,
            intensity=intensity,
            stability=current_state.stability,
            last_updated=time.time()
        )

    def get_statistics(self) -> Dict:
        """Estatísticas do Emotion System"""
        return {
            "agents_tracked": len(self.emotional_states),
            "total_recognitions": self.total_recognitions,
            "total_predictions": self.total_predictions,
            "total_transitions": self.total_transitions,
            "emotion_history_size": len(self.emotion_history),
            "transition_history_size": len(self.transition_history),
            "avg_intensity": sum(s.intensity for s in self.emotional_states.values()) / max(1, len(self.emotional_states)),
            "avg_stability": sum(s.stability for s in self.emotional_states.values()) / max(1, len(self.emotional_states))
        }
