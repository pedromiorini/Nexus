"""POST 59 reminiscence-bump types and clustering, extracted from the legacy core."""

from dataclasses import dataclass
import math
import uuid
from typing import Dict, List, Optional, Tuple

# NEXUS_EXTRACTED_CORE_MODULE


@dataclass
class IdentityTransition:
    """Momento de mudança identitária"""
    transition_id: str
    time_period: Tuple[float, float]  # (start, end)
    transition_type: str  # "formation", "transformation", "consolidation"
    key_memories: List[int]
    identity_shift: str  # Descrição da mudança
    impact_score: float  # 0-1
    cluster_size: int

@dataclass
class ReminiscenceBump:
    """Reminiscence Bump - cluster de memórias de período formativo"""
    bump_id: str
    age_range: Tuple[int, int]  # Faixa etária
    memory_density: float  # Densidade de memórias
    self_defining_count: int
    formative_importance: float  # 0-1
    is_typical: bool = True

class RealReminiscenceBumpClustering:
    """
    POST59: Reminiscence Bump Clustering — REAL Identity Transition Detection

    Clustering de Transições = identificação de momentos de mudança identitária.
    "The Reminiscence Bump marks identity formation" - Rubin, Rahhal & Poon (1998)

    Princípios Centrais:
    - Reminiscence bump: mais memórias de 10-30 anos
    - Identity transitions clustered temporalmente
    - Self-defining memories marcam transições
    - Memória não uniformemente distribuída
    - Formative periods têm densidade alta

    Componentes:
    - Transition Detection: Detecta mudanças identitárias
    - Temporal Clustering: Agrupa memórias por períodos
    - Bump Identification: Identifica reminiscence bumps
    - Density Analysis: Analisa densidade temporal
    - Anchoring: Ancora self em transições

    Multiplica:
    • × POST57 (NarrativeCoherence): Transições em narrativa
    • × POST56 (EmotionalWeighting): Emoções em transições
    • × POST1 (Memory): Clustering de memórias
    • × POST17 (Consciousness): Consciência de mudanças

    Baseado em:
    - Rubin, Rahhal & Poon's Reminiscence Bump (1998)
    - Conway & Holmes' Transition Theory (2004)
    - Berntsen & Rubin's Life Script (2004)
    - Fitzgerald's Bump Theory (1988)

    #NexusPrompt Add TransitionDetection: identifica momentos de mudança identitária.
    Memórias cluster em transitions. Val: self-anchoring+50%.
    Fix: memórias uniformemente distribuídas.
    #NexusEcho
    """

    def __init__(self, memory_system=None, narrative_coherence=None, emotional_weighting=None):
        self.memory = memory_system
        self.narrative = narrative_coherence
        self.emotional = emotional_weighting

        # Transições identitárias detectadas
        self.identity_transitions: List[IdentityTransition] = []

        # Reminiscence bumps
        self.reminiscence_bumps: List[ReminiscenceBump] = []

        # Temporal clusters
        self.temporal_clusters: Dict[str, List[int]] = {}  # period -> memory_ids

        # Estatísticas
        self.total_transitions_detected = 0
        self.avg_cluster_density = 0.0
        self.self_anchoring_score = 0.0

        print("🔄🧬 POST 59 - RealReminiscenceBumpClustering initialized (Identity transition detection active)")

    def detect_identity_transition(self, memory_window: List[int],
                                   time_window: Tuple[float, float]) -> Optional[IdentityTransition]:
        """
        Detectar transição identitária em janela temporal.

        Args:
            memory_window: Memórias no período
            time_window: (start_time, end_time)

        Returns:
            IdentityTransition ou None
        """
        if len(memory_window) < 3:
            return None  # Poucos dados

        # Analisar densidade de self-defining memories
        sdm_count = 0
        if self.narrative:
            for mem_id in memory_window:
                if mem_id in self.narrative.self_defining_memories:
                    sdm_count += 1

        # Threshold: pelo menos 30% self-defining
        if sdm_count / len(memory_window) < 0.3:
            return None

        # Detectar tipo de transição
        transition_type = self._classify_transition_type(memory_window, sdm_count)

        # Identificar mudança identitária
        identity_shift = self._identify_identity_shift(memory_window)

        # Calcular impacto
        impact_score = min(1.0, (sdm_count / len(memory_window)) * 1.5)

        transition = IdentityTransition(
            transition_id=str(uuid.uuid4()),
            time_period=time_window,
            transition_type=transition_type,
            key_memories=memory_window,
            identity_shift=identity_shift,
            impact_score=impact_score,
            cluster_size=len(memory_window)
        )

        self.identity_transitions.append(transition)
        self.total_transitions_detected += 1

        return transition

    def _classify_transition_type(self, memories: List[int], sdm_count: int) -> str:
        """Classificar tipo de transição"""
        ratio = sdm_count / len(memories)

        if ratio > 0.7:
            return "formation"  # Formação intensa
        elif ratio > 0.5:
            return "transformation"  # Transformação
        else:
            return "consolidation"  # Consolidação

    def _identify_identity_shift(self, memories: List[int]) -> str:
        """Identificar natureza da mudança identitária"""
        # Heurística baseada em temas (se disponível narrativa)
        if not self.narrative:
            return "identity_development"

        themes = []
        for mem_id in memories:
            if mem_id in self.narrative.self_defining_memories:
                sdm = self.narrative.self_defining_memories[mem_id]
                themes.extend(sdm.themes)

        if not themes:
            return "identity_development"

        # Tema dominante
        dominant_theme = max(set(themes), key=themes.count)

        theme_descriptions = {
            "agency": "development_of_autonomy",
            "communion": "deepening_of_connections",
            "redemption": "transformation_through_challenge",
            "contamination": "loss_and_adaptation"
        }

        return theme_descriptions.get(dominant_theme, "identity_evolution")

    def cluster_memories_temporally(self, all_memories: List[Tuple[int, float]],
                                   window_size: float = 86400.0 * 365) -> Dict[str, List[int]]:
        """
        Agrupar memórias em clusters temporais.

        Args:
            all_memories: Lista de (memory_id, timestamp)
            window_size: Tamanho da janela (default: 1 ano em segundos)

        Returns:
            Dicionário period_name -> memory_ids
        """
        if isinstance(window_size, bool) or not isinstance(window_size, (int, float)):
            raise ValueError("window_size deve ser um número finito >= 0")
        if not math.isfinite(window_size) or window_size < 0:
            raise ValueError("window_size deve ser um número finito >= 0")
        if not all_memories:
            return {}

        # Ordenar por timestamp
        sorted_memories = sorted(all_memories, key=lambda x: x[1])

        # Criar clusters
        clusters = {}
        current_cluster = []
        current_start = sorted_memories[0][1]
        cluster_id = 0

        for mem_id, timestamp in sorted_memories:
            # Se dentro da janela, adicionar ao cluster atual
            if timestamp - current_start <= window_size:
                current_cluster.append(mem_id)
            else:
                # Finalizar cluster atual
                if current_cluster:
                    period_name = f"period_{cluster_id}"
                    clusters[period_name] = current_cluster
                    cluster_id += 1

                # Iniciar novo cluster
                current_cluster = [mem_id]
                current_start = timestamp

        # Adicionar último cluster
        if current_cluster:
            clusters[f"period_{cluster_id}"] = current_cluster

        self.temporal_clusters = clusters

        # Calcular densidade média
        if clusters:
            densities = [len(mems) for mems in clusters.values()]
            self.avg_cluster_density = sum(densities) / len(densities)

        return clusters

    def identify_reminiscence_bump(self, age_tagged_memories: List[Tuple[int, int]]) -> Optional[ReminiscenceBump]:
        """
        Identificar reminiscence bump (10-30 anos típico).

        Args:
            age_tagged_memories: Lista de (memory_id, age_at_encoding)

        Returns:
            ReminiscenceBump ou None
        """
        if not age_tagged_memories:
            return None

        # Analisar densidade por faixa etária
        age_distribution = {}
        for mem_id, age in age_tagged_memories:
            age_bucket = (age // 5) * 5  # Buckets de 5 anos
            if age_bucket not in age_distribution:
                age_distribution[age_bucket] = []
            age_distribution[age_bucket].append(mem_id)

        # Encontrar pico de densidade
        if not age_distribution:
            return None

        densities = [(age, len(mems)) for age, mems in age_distribution.items()]
        densities.sort(key=lambda x: x[1], reverse=True)

        peak_age, peak_density = densities[0]

        # Verificar se está na faixa típica do bump (10-30 anos).
        is_typical = 10 <= peak_age <= 30

        # Contar self-defining memories no bump
        bump_memories = age_distribution[peak_age]
        sdm_count = 0
        if self.narrative:
            for mem_id in bump_memories:
                if mem_id in self.narrative.self_defining_memories:
                    sdm_count += 1

        # Calcular importância formativa
        total_memories = sum(len(mems) for mems in age_distribution.values())
        formative_importance = peak_density / total_memories if total_memories > 0 else 0

        bump = ReminiscenceBump(
            bump_id=str(uuid.uuid4()),
            age_range=(peak_age, peak_age + 5),
            memory_density=peak_density / 10.0,  # Normalizar
            self_defining_count=sdm_count,
            formative_importance=formative_importance,
            is_typical=is_typical,
        )

        self.reminiscence_bumps.append(bump)

        return bump

    def anchor_self_to_transitions(self) -> float:
        """
        Ancorar self às transições identitárias.

        Returns:
            Self-anchoring score (0-1)
        """
        if not self.identity_transitions:
            return 0.0

        # Self-anchoring = quanto da identidade está ancorada em transições
        total_impact = sum(t.impact_score for t in self.identity_transitions)
        max_possible = len(self.identity_transitions) * 1.0

        self.self_anchoring_score = total_impact / max_possible if max_possible > 0 else 0.0

        return self.self_anchoring_score

    def get_formative_periods(self) -> List[IdentityTransition]:
        """Obter períodos formativos (alto impacto)"""
        return [t for t in self.identity_transitions if t.impact_score > 0.7]

    def get_statistics(self) -> Dict:
        """Estatísticas do Reminiscence Bump Clustering"""
        return {
            "total_transitions_detected": self.total_transitions_detected,
            "reminiscence_bumps": len(self.reminiscence_bumps),
            "temporal_clusters": len(self.temporal_clusters),
            "avg_cluster_density": self.avg_cluster_density,
            "self_anchoring_score": self.self_anchoring_score,
            "formative_periods": len(self.get_formative_periods())
        }

# The legacy facade reexports these objects; reflection and new pickles use this module.
