# NEXUS_EXTRACTED_CORE_MODULE
"""Budget cognitivo extraído do módulo constitucional legado."""
import time
from enum import Enum
from typing import Dict

__all__ = ["ResourceType", "RealCognitiveBudgetEnforcer"]

class ResourceType(Enum):
    REASONING_CYCLES = "reasoning_cycles"
    MEMORY_RETRIEVALS = "memory_retrievals"
    TIME_SECONDS = "time_seconds"
    MEMORY_BYTES = "memory_bytes"
    LOG_ENTRIES = "log_entries"

class RealCognitiveBudgetEnforcer:
    """POST28: Cognitive Budget Enforcer - CONSOLIDADO"""

    def __init__(self):
        self.limits = {
            ResourceType.REASONING_CYCLES: 100,
            ResourceType.MEMORY_RETRIEVALS: 500,
            ResourceType.TIME_SECONDS: 300,
            ResourceType.MEMORY_BYTES: 100_000_000,
            ResourceType.LOG_ENTRIES: 1000
        }
        self.usage = {k: 0 for k in self.limits.keys()}
        self.session_id = None

    def start_session(self):
        """Iniciar sessão de budget"""
        self.session_id = f"SESSION-{int(time.time() * 1000)}"
        self.usage = {k: 0 for k in self.limits.keys()}

    def request_budget(self, resource_type: ResourceType, amount: int) -> bool:
        """Requisitar budget"""
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise TypeError("amount must be a non-negative int")
        return self.usage[resource_type] + amount <= self.limits[resource_type]

    def consume(self, resource_type: ResourceType, amount: float):
        """Consumir budget"""
        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or amount < 0 or amount != amount or abs(amount) == float("inf"):
            raise TypeError("amount must be a finite non-negative number")
        self.usage[resource_type] += amount

    def get_status(self) -> Dict:
        """Obter status"""
        return {
            "session": self.session_id,
            "usage": {k.value: v for k, v in self.usage.items()},
            "limits": {k.value: v for k, v in self.limits.items()}
        }
