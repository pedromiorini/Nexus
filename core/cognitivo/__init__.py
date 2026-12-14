"""Capacidades cognitivas extraídas do monólito core/constitutional_brain.py."""

from core.cognitivo.analogical_reasoning import (
    AnalogyMapping,
    AnalogySituation,
    RealAnalogicalReasoningSystem,
)
from core.cognitivo.belief_tracker import BeliefTracker, BeliefUpdate, MentalState
from core.cognitivo.theory_of_mind import Action, IntentionRecognizer, RealTheoryOfMind
from core.cognitivo.attention import (
    AttentionShift,
    AttentionalFocus,
    AttentionalSpotlight,
    BottomUpAttention,
    RealAttentionSystem,
    StimulusItem,
    TopDownAttention,
)
from core.cognitivo.contextual_memory import (
    ContextEncoder,
    ContextMatch,
    ContextualMemory,
    RealContextualMemorySystem,
)
from core.cognitivo.emotional_memory_weighting import (
    EmotionalMemoryWeight,
    RealEmotionalMemoryWeighting,
)
from core.cognitivo.episodic_future_thinking import (
    FutureEvent,
    ProspectiveMemory,
    RealEpisodicFutureThinkingSystem,
)
from core.cognitivo.incremental_learner import (
    ConsolidationReport,
    LearningEvent,
    RealIncrementalLearner,
)
from core.cognitivo.mental_simulation import (
    MentalScenario,
    MentalSimulationResult,
    RealMentalSimulationSystem,
)
from core.cognitivo.semantic_networks import (
    ConceptNode,
    RealSemanticNetworksSystem,
    SemanticRelation,
)
from core.cognitivo.temporal_reasoning import (
    RealTemporalReasoningEngine,
    TemporalEvent,
    TemporalRelation,
    TemporalSequence,
)
from core.cognitivo.working_memory import (
    CentralExecutive,
    PhonologicalLoop,
    RealWorkingMemorySystem,
    RehearsalEvent,
    VisuospatialSketchpad,
    WorkingMemoryItem,
)

__all__ = [
    "Action",
    "AnalogyMapping",
    "AnalogySituation",
    "BeliefTracker",
    "BeliefUpdate",
    "AttentionShift",
    "AttentionalFocus",
    "AttentionalSpotlight",
    "BottomUpAttention",
    "CentralExecutive",
    "ConceptNode",
    "ConsolidationReport",
    "ContextEncoder",
    "ContextMatch",
    "ContextualMemory",
    "EmotionalMemoryWeight",
    "FutureEvent",
    "IntentionRecognizer",
    "LearningEvent",
    "MentalScenario",
    "MentalSimulationResult",
    "MentalState",
    "PhonologicalLoop",
    "ProspectiveMemory",
    "RealAnalogicalReasoningSystem",
    "RealAttentionSystem",
    "RealContextualMemorySystem",
    "RealEmotionalMemoryWeighting",
    "RealEpisodicFutureThinkingSystem",
    "RealIncrementalLearner",
    "RealMentalSimulationSystem",
    "RealSemanticNetworksSystem",
    "RealTemporalReasoningEngine",
    "RealTheoryOfMind",
    "RealWorkingMemorySystem",
    "RehearsalEvent",
    "SemanticRelation",
    "StimulusItem",
    "TemporalEvent",
    "TemporalRelation",
    "TemporalSequence",
    "TopDownAttention",
    "VisuospatialSketchpad",
    "WorkingMemoryItem",
]
