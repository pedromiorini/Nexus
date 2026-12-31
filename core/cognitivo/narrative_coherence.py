"""POST 57: narrative coherence and life-story construction.

Extracted from ``core.constitutional_brain`` with its legacy public/pickle path
kept available by the facade.
"""
from dataclasses import dataclass
import math
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["LifeChapter", "RealNarrativeCoherenceLayer", "SelfDefiningMemory"]

# NEXUS_EXTRACTED_CORE_MODULE

@dataclass
class SelfDefiningMemory:
    """Memória que define o self (Singer & Blagov 2004)"""
    memory_id: int
    event_description: str
    personal_meaning: str
    identity_relevance: float  # 0-1
    emotional_intensity: float
    life_period: str  # "childhood", "adolescence", "adulthood"
    themes: List[str]  # redemption, contamination, agency, communion
    timestamp: float

@dataclass
class LifeChapter:
    """Capítulo da narrativa de vida (McAdams 2001)"""
    chapter_id: str
    title: str
    time_period: Tuple[float, float]  # (start, end) timestamps
    key_memories: List[int]
    central_theme: str
    emotional_tone: str
    identity_impact: float
class RealNarrativeCoherenceLayer:
    """
    POST57: Narrative Coherence Layer — REAL Life Story Construction
    Narrativa Coerente de Identidade = construção de história de vida coerente.
    "We are the stories we tell" - McAdams (2001)
    Princípios Centrais:
    - Self-defining memories formam narrativa de identidade
    - Life story organizada em capítulos temáticos
    - Temporal coherence: eventos conectados temporalmente
    - Thematic coherence: temas consistentes
    - Causal coherence: relações causais entre eventos
    - Identity integration: narrativa coesa do self
    Componentes:
    - Self-Defining Memory Detection: Identifica memórias definidoras
    - Life Chapter Construction: Organiza em capítulos
    - Thematic Extraction: Extrai temas recorrentes
    - Temporal Structuring: Estrutura temporalmente
    - Coherence Evaluation: Avalia coerência narrativa
    Multiplica:
    • × POST1 (Memory): Organiza memórias em narrativa
    • × POST56 (EmotionalWeighting): Usa memórias emocionais
    • × POST17 (Consciousness): Consciência narrativa do self
    • × POST31 (EpisodicFuture): Projeta narrativa futura
    Baseado em:
    - McAdams' Life Story Theory (2001)
    - Habermas & Bluck's Life Narrative (2000)
    - Conway's Self-Memory System (2005)
    - Singer & Blagov's Self-Defining Memories (2004)
    """
    
    def __init__(self, memory_system=None, emotional_weighting=None, consciousness=None):
        self.memory = memory_system
        self.emotional_weighting = emotional_weighting
        self.consciousness = consciousness
        
        # Self-defining memories
        self.self_defining_memories: Dict[int, SelfDefiningMemory] = {}
        
        # Life chapters
        self.life_chapters: List[LifeChapter] = []
        
        # Narrative themes
        self.narrative_themes: Dict[str, float] = {}  # theme -> strength
        
        # Identity narrative
        self.identity_narrative: List[str] = []  # Ordered narrative
        
        # Estatísticas
        self.total_self_defining_memories = 0
        self.narrative_coherence_score = 0.0
        self.temporal_coherence = 0.0
        self.thematic_coherence = 0.0
        
        print("📖🧬 POST 57 - RealNarrativeCoherenceLayer initialized (Life story construction active)")
    
    def identify_self_defining_memory(self, memory_id: int, 
                                     event_description: str,
                                     context: Dict[str, Any]) -> Optional[SelfDefiningMemory]:
        """
        Identificar se memória é self-defining.
        
        Critérios (Singer & Blagov 2004):
        - Alta relevância para identidade
        - Intensidade emocional significativa
        - Evoca reflexão sobre self
        - Conecta passado-presente-futuro
        
        Args:
            memory_id: ID da memória
            event_description: Descrição do evento
            context: Contexto adicional
        
        Returns:
            SelfDefiningMemory ou None
        """
        # Avaliar relevância para identidade
        identity_relevance = self._assess_identity_relevance(event_description, context)
        
        if identity_relevance < 0.6:
            return None  # Não é self-defining
        
        # Obter intensidade emocional
        emotional_intensity = 0.5
        if self.emotional_weighting and memory_id in self.emotional_weighting.emotional_weights:
            weight = self.emotional_weighting.emotional_weights[memory_id]
            emotional_intensity = weight.emotional_intensity
        
        # Extrair significado pessoal
        personal_meaning = context.get('personal_meaning', 'Significant life event')
        
        # Determinar período de vida
        life_period = context.get('life_period', 'adulthood')
        
        # Extrair temas
        themes = self._extract_themes(event_description, context)
        
        sdm = SelfDefiningMemory(
            memory_id=memory_id,
            event_description=event_description,
            personal_meaning=personal_meaning,
            identity_relevance=identity_relevance,
            emotional_intensity=emotional_intensity,
            life_period=life_period,
            themes=themes,
            timestamp=time.time()
        )
        
        self.self_defining_memories[memory_id] = sdm
        self.total_self_defining_memories += 1
        
        # Atualizar temas narrativos
        for theme in themes:
            self.narrative_themes[theme] = self.narrative_themes.get(theme, 0) + 1
        
        return sdm
    
    def _assess_identity_relevance(self, description: str, context: Dict) -> float:
        """Avaliar relevância para identidade"""
        relevance = 0.5  # Base
        
        # Keywords de identidade
        identity_keywords = ['became', 'realized', 'learned', 'changed', 'grew',
                            'understand', 'who I am', 'my life', 'important to me']
        
        description_lower = description.lower()
        for keyword in identity_keywords:
            if keyword in description_lower:
                relevance += 0.1
        
        # Contexto explícito
        if context.get('identity_relevant', False):
            relevance += 0.3
        
        return min(1.0, relevance)
    
    def _extract_themes(self, description: str, context: Dict) -> List[str]:
        """Extrair temas narrativos (McAdams)"""
        themes = []
        
        desc_lower = description.lower()
        
        # Temas de agência (achievement, power)
        if any(word in desc_lower for word in ['achieved', 'succeeded', 'accomplished', 'overcame']):
            themes.append('agency')
        
        # Temas de comunhão (love, friendship, belonging)
        if any(word in desc_lower for word in ['friend', 'love', 'together', 'belong', 'connected']):
            themes.append('communion')
        
        # Redenção (negative -> positive)
        if any(word in desc_lower for word in ['despite', 'overcame', 'learned from', 'better']):
            themes.append('redemption')
        
        # Contaminação (positive -> negative)
        if any(word in desc_lower for word in ['lost', 'ruined', 'destroyed', 'failed']):
            themes.append('contamination')
        
        return themes if themes else ['neutral']
    
    def construct_life_chapter(self, title: str, start_time: float, end_time: float,
                              memory_ids: List[int]) -> LifeChapter:
        """
        Construir capítulo da narrativa de vida.
        
        Args:
            title: Título do capítulo
            start_time: Início do período
            end_time: Fim do período
            memory_ids: Memórias do capítulo
        
        Returns:
            LifeChapter criado
        """
        for bound in (start_time, end_time):
            if isinstance(bound, bool) or not isinstance(bound, (int, float)) or not math.isfinite(bound):
                raise ValueError("start_time e end_time devem ser números finitos")
        if start_time > end_time:
            raise ValueError("start_time deve ser <= end_time")
        # Identificar tema central
        chapter_themes = []
        for mem_id in memory_ids:
            if mem_id in self.self_defining_memories:
                sdm = self.self_defining_memories[mem_id]
                chapter_themes.extend(sdm.themes)
        
        # Tema mais comum
        if chapter_themes:
            central_theme = max(set(chapter_themes), key=chapter_themes.count)
        else:
            central_theme = 'exploration'
        
        # Tom emocional do capítulo
        emotional_tone = self._assess_chapter_emotional_tone(memory_ids)
        
        # Impacto na identidade
        identity_impact = self._calculate_chapter_identity_impact(memory_ids)
        
        chapter = LifeChapter(
            chapter_id=str(uuid.uuid4()),
            title=title,
            time_period=(start_time, end_time),
            key_memories=memory_ids,
            central_theme=central_theme,
            emotional_tone=emotional_tone,
            identity_impact=identity_impact
        )
        
        self.life_chapters.append(chapter)
        
        return chapter
    
    def _assess_chapter_emotional_tone(self, memory_ids: List[int]) -> str:
        """Avaliar tom emocional de capítulo"""
        if not self.emotional_weighting:
            return "neutral"
        
        valences = []
        for mem_id in memory_ids:
            if mem_id in self.emotional_weighting.emotional_weights:
                weight = self.emotional_weighting.emotional_weights[mem_id]
                valences.append(weight.valence)
        
        if not valences:
            return "neutral"
        
        avg_valence = sum(valences) / len(valences)
        
        if avg_valence > 0.3:
            return "positive"
        elif avg_valence < -0.3:
            return "negative"
        else:
            return "mixed"
    
    def _calculate_chapter_identity_impact(self, memory_ids: List[int]) -> float:
        """Calcular impacto do capítulo na identidade"""
        impacts = []
        
        for mem_id in memory_ids:
            if mem_id in self.self_defining_memories:
                sdm = self.self_defining_memories[mem_id]
                impacts.append(sdm.identity_relevance)
        
        if not impacts:
            return 0.5
        
        return sum(impacts) / len(impacts)
    
    def construct_identity_narrative(self) -> List[str]:
        """
        Construir narrativa coesa de identidade.
        
        Returns:
            Lista de segmentos narrativos ordenados
        """
        narrative = []
        
        # Ordenar capítulos temporalmente
        sorted_chapters = sorted(self.life_chapters, key=lambda c: c.time_period[0])
        
        for chapter in sorted_chapters:
            # Criar segmento narrativo do capítulo
            segment = f"{chapter.title}: "
            
            # Adicionar tema central
            segment += f"A chapter focused on {chapter.central_theme}, "
            
            # Tom emocional
            segment += f"characterized by {chapter.emotional_tone} emotions. "
            
            # Impacto
            impact_desc = "significantly" if chapter.identity_impact > 0.7 else "moderately"
            segment += f"This period {impact_desc} shaped identity."
            
            narrative.append(segment)
        
        self.identity_narrative = narrative
        
        # Avaliar coerência
        self._evaluate_narrative_coherence()
        
        return narrative
    
    def _evaluate_narrative_coherence(self):
        """Avaliar coerência da narrativa"""
        if len(self.life_chapters) < 2:
            self.narrative_coherence_score = 0.5
            return
        
        # Temporal coherence: capítulos em ordem cronológica
        self.temporal_coherence = 1.0  # Assumimos ordem correta
        
        # Thematic coherence: consistência de temas
        all_themes = []
        for chapter in self.life_chapters:
            all_themes.append(chapter.central_theme)
        
        # Diversidade moderada é bom
        unique_themes = len(set(all_themes))
        total_themes = len(all_themes)
        
        # Ideal: 3-5 temas diferentes em 7+ capítulos
        if total_themes > 0:
            theme_ratio = unique_themes / total_themes
            self.thematic_coherence = 1.0 - abs(theme_ratio - 0.5)  # Pico em 0.5
        
        # Coerência geral
        self.narrative_coherence_score = (self.temporal_coherence + self.thematic_coherence) / 2
    
    def get_life_story_summary(self) -> Dict[str, Any]:
        """Obter sumário da história de vida"""
        return {
            "total_chapters": len(self.life_chapters),
            "self_defining_memories": self.total_self_defining_memories,
            "dominant_themes": sorted(self.narrative_themes.items(), 
                                     key=lambda x: x[1], reverse=True)[:3],
            "narrative_coherence": self.narrative_coherence_score,
            "temporal_coherence": self.temporal_coherence,
            "thematic_coherence": self.thematic_coherence,
            "identity_narrative_segments": len(self.identity_narrative)
        }
    
    def get_statistics(self) -> Dict:
        """Estatísticas do Narrative Coherence Layer"""
        return {
            "total_self_defining_memories": self.total_self_defining_memories,
            "life_chapters": len(self.life_chapters),
            "narrative_themes": len(self.narrative_themes),
            "narrative_coherence_score": self.narrative_coherence_score,
            "temporal_coherence": self.temporal_coherence,
            "thematic_coherence": self.thematic_coherence
        }

# Preserve the historical reflection and pickle lookup path.
for _legacy_class in (SelfDefiningMemory, LifeChapter, RealNarrativeCoherenceLayer):
    _legacy_class.__module__ = "core.constitutional_brain"
del _legacy_class
