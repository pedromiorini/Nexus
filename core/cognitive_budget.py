# NEXUS_EXTRACTED_CORE_MODULE
"""Budget cognitivo extraído do módulo constitucional legado."""
import time
import threading
import weakref
from enum import Enum
from typing import Dict

__all__ = ["ResourceType", "RealCognitiveBudgetEnforcer"]

class ResourceType(Enum):
    REASONING_CYCLES = "reasoning_cycles"
    MEMORY_RETRIEVALS = "memory_retrievals"
    TIME_SECONDS = "time_seconds"
    MEMORY_BYTES = "memory_bytes"
    LOG_ENTRIES = "log_entries"


class _BudgetReservation:
    """Capability opaca emitida pelo enforcer para uma reserva já contabilizada."""
    __slots__ = ("__weakref__",)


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
        self._budget_lock = threading.RLock()
        self._reservations = weakref.WeakKeyDictionary()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_budget_lock", None)
        state.pop("_reservations", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._budget_lock = threading.RLock()
        self._reservations = weakref.WeakKeyDictionary()

    def start_session(self):
        """Iniciar sessão de budget"""
        with self._budget_lock:
            self.session_id = f"SESSION-{int(time.time() * 1000)}"
            self.usage = {k: 0 for k in self.limits.keys()}
            self._reservations.clear()

    def can_request_budget(self, resource_type: ResourceType, amount: int) -> bool:
        """Consultar disponibilidade sem reservar."""
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise TypeError("amount must be a non-negative int")
        with self._budget_lock:
            return self.usage[resource_type] + amount <= self.limits[resource_type]

    def request_budget(self, resource_type: ResourceType, amount: int) -> bool:
        """Consultar se ``amount`` unidades cabem, sem atualizar o uso."""
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise TypeError("amount must be a non-negative int")
        with self._budget_lock:
            return self.usage[resource_type] + amount <= self.limits[resource_type]

    def reserve_budget(self, resource_type: ResourceType, amount: int) -> bool:
        """Reservar atomicamente ``amount`` unidades dentro do limite."""
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise TypeError("amount must be a non-negative int")
        with self._budget_lock:
            current = self.usage[resource_type]
            if current + amount > self.limits[resource_type]:
                return False
            self.usage[resource_type] = current + amount
            return True

    def reserve_budget_with_token(self, resource_type: ResourceType, amount: int):
        """Reservar atomicamente e devolver uma capability autenticável de uso único.

        ``False`` significa limite excedido. ``consume_reservation`` exige a mesma identidade
        emitida aqui; um valor equivalente ou uma flag não representa reserva.
        """
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise TypeError("amount must be a non-negative int")
        with self._budget_lock:
            current = self.usage[resource_type]
            if current + amount > self.limits[resource_type]:
                return False
            self.usage[resource_type] = current + amount
            token = _BudgetReservation()
            self._reservations[token] = (resource_type, amount)
            return token

    def consume_reservation(self, token, resource_type: ResourceType, amount: int) -> bool:
        """Validar e consumir uma única vez a capability emitida para a reserva."""
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise TypeError("amount must be a non-negative int")
        if not isinstance(token, _BudgetReservation):
            return False
        with self._budget_lock:
            reservation = self._reservations.get(token)
            if reservation != (resource_type, amount):
                return False
            del self._reservations[token]
            return True

    def is_reservation(self, token, resource_type: ResourceType, amount: int) -> bool:
        """Validar uma capability emitida sem consumi-la nem alterar o uso."""
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise TypeError("amount must be a non-negative int")
        if not isinstance(token, _BudgetReservation):
            return False
        with self._budget_lock:
            return self._reservations.get(token) == (resource_type, amount)

    def consume(self, resource_type: ResourceType, amount: float):
        """Consumir se couber no limite; retorna False sem alterar o uso quando excederia."""
        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or amount < 0 or amount != amount or abs(amount) == float("inf"):
            raise TypeError("amount must be a finite non-negative number")
        with self._budget_lock:
            current = self.usage[resource_type]
            if current + amount > self.limits[resource_type]:
                return False
            self.usage[resource_type] = current + amount
            return True

    def get_status(self) -> Dict:
        """Obter status"""
        with self._budget_lock:
            return {
                "session": self.session_id,
                "usage": {k.value: v for k, v in self.usage.items()},
                "limits": {k.value: v for k, v in self.limits.items()}
            }
