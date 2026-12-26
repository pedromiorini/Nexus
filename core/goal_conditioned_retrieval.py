"""Move-only extraction of the existing POST58 goal-conditioned retrieval."""
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

# NEXUS_EXTRACTED_CORE_MODULE

# ═══════════════════════════════════════════════════════════════════════════
# MÓDULO 58: GOAL-CONDITIONED RETRIEVAL (POST 58)
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class WorkingSelf:
    """Working Self - representação dinâmica do self atual (Conway 2005)"""
    current_goals: List[str]
    active_concerns: List[str]
    goal_priorities: Dict[str, float]  # goal -> priority (0-1)
    temporal_focus: str  # "past", "present", "future"
    self_relevance_threshold: float  # Threshold para retrieval
    last_updated: float

@dataclass
class GoalRelevanceScore:
    """Score de relevância de memória para objetivo"""
    memory_id: int
    goal: str
    relevance_score: float  # 0-1
    alignment_type: str  # "supports", "conflicts", "neutral"
    justification: str

class RealGoalConditionedRetrieval:
    """
    POST58: Goal-Conditioned Retrieval — REAL Goal-Gated Memory Access

    Retrieval Filtrado por Objetivos = memórias recuperadas baseadas em objetivos atuais.
    "The Working Self gates memory access" - Conway & Pleydell-Pearce (2000)

    Princípios Centrais:
    - Working Self representa objetivos e concerns atuais
    - Retrieval é filtrado por relevância aos objetivos
    - Goal-congruent memories têm prioridade
    - Self-relevance dinâmico (muda com objetivos)
    - Goal-memory alignment aumenta recall

    Componentes:
    - Working Self Representation: Modelo dinâmico do self
    - Goal Gating: Filtra retrieval por objetivos
    - Relevance Scoring: Calcula relevância goal-memory
    - Priority Weighting: Pondera por prioridade de goal
    - Dynamic Updating: Atualiza Working Self

    Multiplica:
    • × POST1 (Memory): Filtra acesso à memória
    • × POST57 (NarrativeCoherence): Goals moldam narrativa
    • × POST17 (Consciousness): Consciência de objetivos
    • × POST5 (Planning): Goals guiam planejamento

    Baseado em:
    - Conway & Pleydell-Pearce's Self-Memory System (2000)
    - Markus & Nurius' Possible Selves (1986)
    - Austin & Vancouver's Goal Theory (1996)
    - Klein & Loftus' Self-Reference Effect (1988)

    #NexusPrompt Impl GoalGating: retrieval filtrado por objetivos atuais.
    WorkingSelf dinamicamente atualizado. Val: relevance+40%.
    Fix: recall irrelevante.
    #NexusEcho
    """

    def __init__(self, memory_system=None, consciousness=None, narrative_coherence=None):
        self.memory = memory_system
        self.consciousness = consciousness
        self.narrative = narrative_coherence

        # Working Self dinâmico
        self.working_self: Optional[WorkingSelf] = None

        # Goal-memory mappings
        self.goal_memory_relevance: Dict[str, List[GoalRelevanceScore]] = {}

        # Estatísticas
        self.total_goal_gated_retrievals = 0
        self.avg_relevance_boost = 0.0
        self.goals_tracked = 0

        # Inicializar Working Self
        self._initialize_working_self()

        print("🎯📝 POST 58 - RealGoalConditionedRetrieval initialized (Goal-gated memory access active)")

    def _initialize_working_self(self):
        """Inicializar Working Self com defaults"""
        self.working_self = WorkingSelf(
            current_goals=["understand", "learn", "communicate"],
            active_concerns=["coherence", "accuracy", "helpfulness"],
            goal_priorities={"understand": 0.9, "learn": 0.8, "communicate": 0.85},
            temporal_focus="present",
            self_relevance_threshold=0.3,
            last_updated=time.time()
        )

    def update_working_self(self, new_goals: List[str],
                           priorities: Optional[Dict[str, float]] = None,
                           temporal_focus: str = "present"):
        """
        Atualizar Working Self com novos objetivos.

        Args:
            new_goals: Novos objetivos atuais
            priorities: Prioridades dos objetivos (0-1)
            temporal_focus: Foco temporal (past/present/future)
        """
        if not priorities:
            # Prioridades uniformes
            priorities = {goal: 0.7 for goal in new_goals}

        # Mesclar com objetivos existentes (momentum)
        merged_goals = list(set(self.working_self.current_goals + new_goals))

        # Atualizar prioridades
        merged_priorities = self.working_self.goal_priorities.copy()
        merged_priorities.update(priorities)

        self.working_self = WorkingSelf(
            current_goals=merged_goals,
            active_concerns=self.working_self.active_concerns,
            goal_priorities=merged_priorities,
            temporal_focus=temporal_focus,
            self_relevance_threshold=self.working_self.self_relevance_threshold,
            last_updated=time.time()
        )

        self.goals_tracked = len(merged_goals)

    def goal_gated_retrieval(self, query: str,
                            candidate_memories: List[int],
                            top_k: int = 10) -> List[int]:
        """
        Retrieval filtrado por objetivos atuais.

        Args:
            query: Query de busca
            candidate_memories: Memórias candidatas
            top_k: Número de resultados

        Returns:
            Lista de memory_ids filtrados e ranqueados por relevância a goals
        """
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
            raise ValueError("top_k deve ser inteiro >= 0")
        self.total_goal_gated_retrievals += 1

        # Calcular relevância de cada memória para objetivos atuais
        scored_memories = []

        for mem_id in candidate_memories:
            # Calcular relevância para cada goal ativo
            total_relevance = 0.0

            for goal in self.working_self.current_goals:
                relevance = self._assess_goal_memory_relevance(mem_id, goal, query)
                priority = self.working_self.goal_priorities.get(goal, 0.5)

                # Ponderar por prioridade do goal
                weighted_relevance = relevance.relevance_score * priority
                total_relevance += weighted_relevance

            # Média ponderada
            if self.working_self.current_goals:
                avg_relevance = total_relevance / len(self.working_self.current_goals)
            else:
                avg_relevance = 0.5

            # Filtrar por threshold
            if avg_relevance >= self.working_self.self_relevance_threshold:
                scored_memories.append((mem_id, avg_relevance))

        # Ordenar por relevância
        scored_memories.sort(key=lambda x: x[1], reverse=True)

        # Top-K
        filtered_ids = [mem_id for mem_id, _ in scored_memories[:top_k]]

        # Update statistics
        if scored_memories:
            avg_boost = sum(score for _, score in scored_memories) / len(scored_memories)
            self.avg_relevance_boost = (self.avg_relevance_boost + avg_boost) / 2

        return filtered_ids

    def _assess_goal_memory_relevance(self, memory_id: int, goal: str, query: str) -> GoalRelevanceScore:
        """
        Avaliar relevância de memória para objetivo.

        Args:
            memory_id: ID da memória
            goal: Objetivo atual
            query: Query de contexto

        Returns:
            GoalRelevanceScore
        """
        # Heurísticas de relevância (simplificadas)
        relevance_score = 0.5  # Base
        alignment_type = "neutral"
        justification = ""

        # Keyword matching básico
        query_lower = query.lower()
        goal_lower = goal.lower()

        # Goals de aprendizado
        if "learn" in goal_lower:
            if any(word in query_lower for word in ["new", "discover", "understand", "knowledge"]):
                relevance_score = 0.8
                alignment_type = "supports"
                justification = "Learning-oriented query matches learning goal"

        # Goals de comunicação
        if "communicate" in goal_lower or "help" in goal_lower:
            if any(word in query_lower for word in ["explain", "help", "answer", "tell"]):
                relevance_score = 0.85
                alignment_type = "supports"
                justification = "Communication query matches communication goal"

        # Goals de compreensão
        if "understand" in goal_lower:
            if any(word in query_lower for word in ["why", "how", "what", "explain"]):
                relevance_score = 0.75
                alignment_type = "supports"
                justification = "Understanding query matches comprehension goal"

        # Goal-memory mapping
        score = GoalRelevanceScore(
            memory_id=memory_id,
            goal=goal,
            relevance_score=relevance_score,
            alignment_type=alignment_type,
            justification=justification
        )

        # Cache relevance
        if goal not in self.goal_memory_relevance:
            self.goal_memory_relevance[goal] = []
        self.goal_memory_relevance[goal].append(score)

        return score

    def get_goal_aligned_memories(self, goal: str, limit: int = 20) -> List[int]:
        """
        Recuperar memórias alinhadas com objetivo específico.

        Args:
            goal: Objetivo alvo
            limit: Máximo de memórias

        Returns:
            Lista de memory_ids alinhados
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit deve ser inteiro >= 0")
        if goal not in self.goal_memory_relevance:
            return []

        # Ordenar por relevância
        scored = sorted(self.goal_memory_relevance[goal],
                       key=lambda x: x.relevance_score, reverse=True)

        # Filtrar apenas "supports"
        aligned = [s.memory_id for s in scored if s.alignment_type == "supports"]

        return aligned[:limit]

    def get_statistics(self) -> Dict:
        """Estatísticas do Goal-Conditioned Retrieval"""
        return {
            "total_goal_gated_retrievals": self.total_goal_gated_retrievals,
            "avg_relevance_boost": self.avg_relevance_boost,
            "active_goals": len(self.working_self.current_goals) if self.working_self else 0,
            "goals_tracked": self.goals_tracked,
            "goal_memory_mappings": len(self.goal_memory_relevance)
        }


# The facade reexports these objects; metadata stays with this module so direct
# imports remain resolvable without importing the monolith.
