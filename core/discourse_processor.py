# NEXUS_EXTRACTED_CORE_MODULE
"""Tipos e heurísticas de processamento discursivo do Nexus."""
from dataclasses import dataclass
import time
from typing import List, Tuple
import uuid


@dataclass
class DiscourseStructure:
    """Estrutura de discurso"""
    discourse_id: str
    segments: List[str]
    relations: List[Tuple[str, str, str]]  # (segment1, relation, segment2)
    coherence_score: float
    timestamp: float


class DiscourseProcessor:
    """Processamento discursivo heurístico por marcadores e overlap lexical.

    RST é apenas uma referência conceitual: esta classe não implementa um
    parser formal de Rhetorical Structure Theory.
    """

    def __init__(self):
        # Relações discursivas comuns
        self.discourse_relations = [
            "elaboration",      # elaborar ponto
            "contrast",         # contraste
            "cause",           # causa
            "result",          # resultado
            "condition",       # condição
            "sequence",        # sequência temporal
            "background",      # background info
            "evaluation"       # avaliação
        ]

    def process_discourse(self, segments: List[str]) -> DiscourseStructure:
        """
        Processar estrutura de discurso.

        Args:
            segments: Segmentos de texto (sentenças)

        Returns:
            DiscourseStructure
        """
        # Identificar relações entre segmentos
        relations = []

        for i in range(len(segments) - 1):
            relation_type = self._identify_relation(segments[i], segments[i + 1])
            relations.append((f"seg_{i}", relation_type, f"seg_{i+1}"))

        # Avaliar coerência
        coherence = self._assess_coherence(segments, relations)

        discourse = DiscourseStructure(
            discourse_id=str(uuid.uuid4()),
            segments=segments,
            relations=relations,
            coherence_score=coherence,
            timestamp=time.time()
        )

        return discourse

    def _identify_relation(self, seg1: str, seg2: str) -> str:
        """Identificar relação discursiva entre segmentos"""
        # Simplificado: usar marcadores discursivos
        seg2_lower = str(seg2).lower()

        if any(word in seg2_lower for word in ["but", "however", "although"]):
            return "contrast"

        if any(word in seg2_lower for word in ["because", "since", "as"]):
            return "cause"

        if any(word in seg2_lower for word in ["therefore", "thus", "so"]):
            return "result"

        if any(word in seg2_lower for word in ["if", "when", "unless"]):
            return "condition"

        if any(word in seg2_lower for word in ["then", "next", "after"]):
            return "sequence"

        if any(word in seg2_lower for word in ["also", "moreover", "furthermore"]):
            return "elaboration"

        return "elaboration"  # Default

    def _assess_coherence(self, segments: List[str], relations: List) -> float:
        """Avaliar coerência do discurso (0-1)"""
        if not segments:
            return 0.0

        # Coerência baseada em:
        # 1. Número de relações identificadas
        # 2. Consistência lexical entre segmentos

        # Factor 1: Relações identificadas
        relation_score = len(relations) / max(1, len(segments) - 1)

        # Factor 2: Overlap lexical
        total_overlap = 0
        for i in range(len(segments) - 1):
            words1 = set(str(segments[i]).lower().split())
            words2 = set(str(segments[i + 1]).lower().split())
            overlap = len(words1 & words2) / max(1, len(words1 | words2))
            total_overlap += overlap

        overlap_score = total_overlap / max(1, len(segments) - 1)

        # Coherence = média dos fatores
        coherence = (relation_score + overlap_score) / 2.0

        return min(1.0, coherence)


__all__ = ["DiscourseStructure", "DiscourseProcessor"]
