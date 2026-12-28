# NEXUS_EXTRACTED_CORE_MODULE
"""Geração de perguntas por curiosidade, extraída da fachada constitucional."""
from dataclasses import dataclass
import math
import random
import time
import uuid

__all__ = ["Question", "QuestionGenerator"]


@dataclass
class Question:
    """Pergunta gerada por curiosidade"""

    question_id: str
    question_text: str
    question_type: str  # "what", "why", "how", "when", "where", "who"
    motivation: float  # Quão curioso sobre isso (0-1)
    knowledge_gap: str  # O que não sabemos
    timestamp: float


class QuestionGenerator:
    """
    Gerador de Perguntas.

    Curiosidade manifesta-se em fazer perguntas.
    "What?", "Why?", "How?"
    """

    def __init__(self):
        # Tipos de perguntas
        self.question_types = ["what", "why", "how", "when", "where", "who"]

        # Templates
        self.question_templates = {
            "what": "What is {topic}?",
            "why": "Why does {topic} happen?",
            "how": "How does {topic} work?",
            "when": "When does {topic} occur?",
            "where": "Where can I find {topic}?",
            "who": "Who is related to {topic}?",
        }

    def generate_question(self, knowledge_gap: str, motivation: float = 0.7) -> Question:
        """
        Gerar pergunta sobre lacuna de conhecimento.

        Args:
            knowledge_gap: O que não sabemos
            motivation: Quão curioso (0-1)

        Returns:
            Pergunta gerada
        """
        if isinstance(motivation, bool) or not isinstance(motivation, (int, float)):
            raise ValueError("motivation deve ser um número finito em [0, 1]")
        if not math.isfinite(motivation) or motivation < 0 or motivation > 1:
            raise ValueError("motivation deve ser um número finito em [0, 1]")
        # Escolher tipo de pergunta (priorizar "what" e "why")
        question_type_weights = {
            "what": 0.3,
            "why": 0.3,
            "how": 0.2,
            "when": 0.05,
            "where": 0.05,
            "who": 0.1,
        }
        # Weighted random choice
        question_type = random.choices(
            list(question_type_weights.keys()),
            weights=list(question_type_weights.values()),
        )[0]
        # Gerar texto da pergunta
        template = self.question_templates[question_type]
        question_text = template.format(topic=knowledge_gap)
        return Question(
            question_id=str(uuid.uuid4()),
            question_text=question_text,
            question_type=question_type,
            motivation=motivation,
            knowledge_gap=knowledge_gap,
            timestamp=time.time(),
        )

    def generate_followup(self, previous_answer: str, topic: str) -> Question:
        """Gerar pergunta de follow-up"""
        # Perguntas de follow-up são geralmente "why" ou "how"
        followup_types = ["why", "how"]
        question_type = random.choice(followup_types)
        template = self.question_templates[question_type]
        question_text = template.format(topic=f"{topic} (follow-up)")
        return Question(
            question_id=str(uuid.uuid4()),
            question_text=question_text,
            question_type=question_type,
            motivation=0.6,  # Slightly lower than initial
            knowledge_gap=f"deeper understanding of {topic}",
            timestamp=time.time(),
        )
