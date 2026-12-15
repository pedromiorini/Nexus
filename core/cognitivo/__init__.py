"""Capacidades cognitivas extraídas do monólito core/constitutional_brain.py.

As exportações são carregadas sob demanda para que importar um módulo cognitivo
isolado não importe também todos os seus irmãos.
"""
from importlib import import_module

_EXPORTS_BY_MODULE = {
    "analogical_reasoning": (
        "AnalogyMapping",
        "AnalogySituation",
        "RealAnalogicalReasoningSystem",
    ),
    "belief_tracker": (
        "BeliefTracker",
        "BeliefUpdate",
        "MentalState",
    ),
    "theory_of_mind": (
        "Action",
        "IntentionRecognizer",
        "RealTheoryOfMind",
    ),
    "attention": (
        "AttentionShift",
        "AttentionalFocus",
        "AttentionalSpotlight",
        "BottomUpAttention",
        "RealAttentionSystem",
        "StimulusItem",
        "TopDownAttention",
    ),
    "contextual_memory": (
        "ContextEncoder",
        "ContextMatch",
        "ContextualMemory",
        "RealContextualMemorySystem",
    ),
    "emotional_memory_weighting": (
        "EmotionalMemoryWeight",
        "RealEmotionalMemoryWeighting",
    ),
    "episodic_future_thinking": (
        "FutureEvent",
        "ProspectiveMemory",
        "RealEpisodicFutureThinkingSystem",
    ),
    "incremental_learner": (
        "ConsolidationReport",
        "LearningEvent",
        "RealIncrementalLearner",
    ),
    "knowledge_graph": (
        "Entity",
        "QueryResult",
        "RealKnowledgeGraph",
        "Relation",
    ),
    "mental_simulation": (
        "MentalScenario",
        "MentalSimulationResult",
        "RealMentalSimulationSystem",
    ),
    "narrative_coherence": (
        "LifeChapter",
        "RealNarrativeCoherenceLayer",
        "SelfDefiningMemory",
    ),
    "semantic_networks": (
        "ConceptNode",
        "RealSemanticNetworksSystem",
        "SemanticRelation",
    ),
    "swarm_intelligence": (
        "AgentPerspective",
        "RealSwarmIntelligence",
        "SwarmAgent",
        "SwarmDecision",
        "Vote",
        "VoteType",
    ),
    "temporal_reasoning": (
        "RealTemporalReasoningEngine",
        "TemporalEvent",
        "TemporalRelation",
        "TemporalSequence",
    ),
    "working_memory": (
        "CentralExecutive",
        "PhonologicalLoop",
        "RealWorkingMemorySystem",
        "RehearsalEvent",
        "VisuospatialSketchpad",
        "WorkingMemoryItem",
    ),
}

_EXPORT_TO_MODULE = {
    name: module_name
    for module_name, names in _EXPORTS_BY_MODULE.items()
    for name in names
}

__all__ = [
    "Action",
    "AgentPerspective",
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
    "Entity",
    "FutureEvent",
    "IntentionRecognizer",
    "LearningEvent",
    "LifeChapter",
    "MentalScenario",
    "MentalSimulationResult",
    "MentalState",
    "PhonologicalLoop",
    "ProspectiveMemory",
    "QueryResult",
    "RealAnalogicalReasoningSystem",
    "RealAttentionSystem",
    "RealContextualMemorySystem",
    "RealEmotionalMemoryWeighting",
    "RealEpisodicFutureThinkingSystem",
    "RealKnowledgeGraph",
    "Relation",
    "RealIncrementalLearner",
    "RealMentalSimulationSystem",
    "RealNarrativeCoherenceLayer",
    "RealSemanticNetworksSystem",
    "RealSwarmIntelligence",
    "RealTemporalReasoningEngine",
    "RealTheoryOfMind",
    "RealWorkingMemorySystem",
    "RehearsalEvent",
    "SemanticRelation",
    "SelfDefiningMemory",
    "StimulusItem",
    "SwarmAgent",
    "SwarmDecision",
    "TemporalEvent",
    "TemporalRelation",
    "TemporalSequence",
    "TopDownAttention",
    "VisuospatialSketchpad",
    "Vote",
    "VoteType",
    "WorkingMemoryItem",
]


def __getattr__(name: str):
    if name in _EXPORTS_BY_MODULE:
        module = import_module(f".{name}", __name__)
        globals()[name] = module
        return module

    module_name = _EXPORT_TO_MODULE.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module = import_module(f".{module_name}", __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__) | set(_EXPORTS_BY_MODULE))
