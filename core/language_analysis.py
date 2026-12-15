"""Heuristics for semantic and pragmatic language analysis."""

# NEXUS_EXTRACTED_CORE_MODULE

from dataclasses import dataclass
from typing import Any, Dict, List

__all__ = (
    "LanguageAnalysis",
    "IntentRecognition",
    "SemanticParser",
    "PragmaticsAnalyzer",
)


@dataclass
class LanguageAnalysis:
    """Análise linguística completa de um enunciado"""
    text: str
    semantic_structure: Dict[str, Any]
    pragmatic_features: Dict[str, Any]
    discourse_relations: List[str]
    intent: str
    speech_acts: List[str]
    implicatures: List[str]
    confidence: float
    timestamp: float


@dataclass
class IntentRecognition:
    """Reconhecimento de intenção comunicativa"""
    intent_id: str
    intent_type: str  # "inform", "request", "command", "question", "express"
    confidence: float
    parameters: Dict[str, Any]
    timestamp: float


class SemanticParser:
    """
    Parser Semântico.

    Extrai estrutura semântica de enunciados.
    Baseado em semantic role labeling e frame semantics.
    """

    def __init__(self):
        # Papéis semânticos comuns
        self.semantic_roles = [
            "agent", "patient", "theme", "experiencer",
            "instrument", "location", "time", "manner"
        ]

    def parse(self, text: str) -> Dict[str, Any]:
        """
        Parse semântico de texto.

        Args:
            text: Texto a analisar

        Returns:
            Estrutura semântica
        """
        words = str(text).lower().split()

        # Identificar predicado (verbo principal)
        predicate = self._identify_predicate(words)

        # Identificar argumentos
        arguments = self._identify_arguments(words, predicate)

        # Identificar modificadores
        modifiers = self._identify_modifiers(words)

        semantic_structure = {
            "predicate": predicate,
            "arguments": arguments,
            "modifiers": modifiers,
            "frame": self._identify_frame(predicate)
        }

        return semantic_structure

    def _identify_predicate(self, words: List[str]) -> str:
        """Identificar predicado principal"""
        # Verbos comuns
        verbs = ["is", "are", "was", "were", "do", "does", "did",
                "have", "has", "had", "go", "get", "make", "see",
                "know", "think", "say", "tell", "want", "need"]

        for word in words:
            if word in verbs:
                return word

        return words[0] if words else "unknown"

    def _identify_arguments(self, words: List[str], predicate: str) -> Dict[str, List[str]]:
        """Identificar argumentos semânticos"""
        arguments = {
            "agent": [],
            "patient": [],
            "theme": []
        }

        # Simplificado: palavras antes do predicado = agent
        # palavras depois = patient/theme
        predicate_idx = words.index(predicate) if predicate in words else 0

        if predicate_idx > 0:
            arguments["agent"] = words[:predicate_idx]

        if predicate_idx < len(words) - 1:
            arguments["patient"] = words[predicate_idx + 1:]

        return arguments

    def _identify_modifiers(self, words: List[str]) -> List[str]:
        """Identificar modificadores"""
        modifiers = []

        # Advérbios, adjetivos, preposições
        modifier_words = ["very", "quickly", "slowly", "well", "badly",
                         "in", "on", "at", "with", "from", "to"]

        for word in words:
            if word in modifier_words:
                modifiers.append(word)

        return modifiers

    def _identify_frame(self, predicate: str) -> str:
        """Identificar frame semântico"""
        # Frames comuns
        frames = {
            "know": "cognition",
            "think": "cognition",
            "see": "perception",
            "hear": "perception",
            "go": "motion",
            "come": "motion",
            "give": "transfer",
            "take": "transfer",
            "say": "communication",
            "tell": "communication"
        }

        return frames.get(predicate, "general_action")


class PragmaticsAnalyzer:
    """
    Analisador Pragmático.

    Analisa significado contextual e intenções.
    Baseado em Grice's maxims e Speech Act Theory.
    """

    def __init__(self, theory_of_mind=None):
        self.tom = theory_of_mind

        # Tipos de atos de fala
        self.speech_act_types = [
            "assertive",    # afirmar algo
            "directive",    # pedir/comandar
            "commissive",   # prometer/comprometer
            "expressive",   # expressar emoção
            "declarative"   # declarar mudança
        ]

    def analyze_pragmatics(self, text: str, context: Dict[str, Any] | None = None) -> Dict[str, Any]:
        """
        Análise pragmática.

        Args:
            text: Texto a analisar
            context: Contexto conversacional

        Returns:
            Features pragmáticas
        """
        context = context or {}

        # Identificar ato de fala
        speech_act = self._identify_speech_act(text)

        # Detectar implicaturas
        implicatures = self._detect_implicatures(text, context)

        # Analisar polidez
        politeness = self._analyze_politeness(text)

        # Detectar ironia/sarcasmo
        irony = self._detect_irony(text)

        pragmatic_features = {
            "speech_act": speech_act,
            "implicatures": implicatures,
            "politeness_level": politeness,
            "is_ironic": irony,
            "formality": self._assess_formality(text)
        }

        return pragmatic_features

    def _identify_speech_act(self, text: str) -> str:
        """Identificar tipo de ato de fala"""
        text_lower = str(text).lower()

        # Assertive
        if any(word in text_lower for word in ["is", "are", "was", "were", "have", "has"]):
            return "assertive"

        # Directive (questions, commands)
        if text.strip().endswith("?"):
            return "directive"
        if any(word in text_lower for word in ["please", "could you", "would you"]):
            return "directive"

        # Expressive
        if any(word in text_lower for word in ["sorry", "thank", "congratulations", "wow"]):
            return "expressive"

        # Commissive
        if any(word in text_lower for word in ["will", "promise", "guarantee"]):
            return "commissive"

        return "assertive"  # Default

    def _detect_implicatures(self, text: str, context: Dict) -> List[str]:
        """Detectar implicaturas conversacionais"""
        implicatures = []

        # Implicatura por violação de máximas de Grice
        if "well" in text.lower() or "actually" in text.lower():
            implicatures.append("hedging_uncertainty")

        if "but" in text.lower():
            implicatures.append("contrast_expectation")

        if len(text.split()) < 5:
            implicatures.append("possible_underspecification")

        return implicatures

    def _analyze_politeness(self, text: str) -> float:
        """Analisar nível de polidez (0-1)"""
        politeness_markers = ["please", "could", "would", "kindly", "thank", "sorry"]

        text_lower = str(text).lower()
        polite_count = sum(1 for marker in politeness_markers if marker in text_lower)

        # Normalize
        politeness = min(1.0, polite_count / 2.0)

        return politeness

    def _detect_irony(self, text: str) -> bool:
        """Detectar ironia/sarcasmo"""
        # Simplificado: palavras exageradas
        exaggeration_words = ["absolutely", "totally", "completely", "obviously", "clearly"]

        text_lower = str(text).lower()
        has_exaggeration = any(word in text_lower for word in exaggeration_words)

        # Se tem exageração + sentimento negativo = possível ironia
        negative_words = ["terrible", "awful", "worst", "horrible"]
        has_negative = any(word in text_lower for word in negative_words)

        return has_exaggeration and has_negative

    def _assess_formality(self, text: str) -> str:
        """Avaliar formalidade"""
        formal_markers = ["furthermore", "therefore", "consequently", "regarding"]
        informal_markers = ["gonna", "wanna", "yeah", "nah", "kinda"]

        text_lower = str(text).lower()

        formal_count = sum(1 for marker in formal_markers if marker in text_lower)
        informal_count = sum(1 for marker in informal_markers if marker in text_lower)

        if formal_count > informal_count:
            return "formal"
        elif informal_count > formal_count:
            return "informal"
        else:
            return "neutral"
