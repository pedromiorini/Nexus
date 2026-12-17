# NEXUS_EXTRACTED_CORE_MODULE
"""Standalone attention-routing data types and routing system."""
from dataclasses import dataclass
from typing import Dict, List, Optional
import uuid

__all__ = (
    "AttentionRequest",
    "AttentionRoute",
    "AttentionAllocation",
    "RealAttentionRoutingSystem",
)


@dataclass
class AttentionRequest:
    """Requisição de atenção"""
    request_id: str
    source_module: str
    priority: float  # 0-1
    urgency: float  # 0-1
    content: str

@dataclass
class AttentionRoute:
    """Rota de atenção"""
    route_id: str
    request: AttentionRequest
    target_modules: List[str]
    routing_score: float  # 0-1

@dataclass
class AttentionAllocation:
    """Alocação de atenção"""
    allocation_id: str
    module: str
    attention_amount: float  # 0-1
    duration: float

class RealAttentionRoutingSystem:
    """
    POST49: Attention Routing & Priority System — REAL Intelligent Attention Management

    Attention Routing = rotear atenção inteligentemente baseado em prioridades e urgência.
    "Attention is the rarest and purest form of generosity" - Simone Weil

    Princípios Centrais:
    - Priority-based routing: Roteamento baseado em prioridade
    - Urgency weighting: Peso por urgência
    - Dynamic allocation: Alocação dinâmica de atenção
    - Conflict resolution: Resolver conflitos de atenção
    - Adaptive routing: Roteamento adaptativo

    Componentes:
    1. Priority Evaluator: Avalia prioridade de requisições
    2. Route Planner: Planeja rotas de atenção
    3. Attention Allocator: Aloca atenção aos módulos
    4. Conflict Resolver: Resolve conflitos de atenção
    5. Performance Monitor: Monitora eficiência de roteamento

    Multiplica:
    • × POST25 (Attention): Attention básica + routing avançado
    • × POST8 (Executive): Executive usa routing para controle
    • × POST7 (Router): CentralRouter + AttentionRouting = orquestração total
    • × POST55 (Integration): Integration orquestra atenção global

    Baseado em:
    - Attention Mechanisms (Bahdanau et al., 2015)
    - Priority Queuing (Kleinrock, 1976)
    - Resource Allocation (Bertsimas & Tsitsiklis, 1997)
    - Cognitive Control (Miller & Cohen, 2001)
    """

    def __init__(self, attention=None, executive=None, router=None):
        self.attention = attention
        self.executive = executive
        self.router = router

        # Attention requests queue
        self.request_queue: List[AttentionRequest] = []

        # Active routes
        self.active_routes: List[AttentionRoute] = []

        # Allocations
        self.allocations: List[AttentionAllocation] = []

        # Estatísticas
        self.total_requests = 0
        self.total_routes = 0
        self.total_allocations = 0
        self.avg_routing_score = 0.0

        print("🎯🔀 POST 49 - RealAttentionRoutingSystem initialized (Attention routing active)")

    def submit_attention_request(self, source_module: str,
                                 content: str,
                                 priority: float = 0.5,
                                 urgency: float = 0.5) -> AttentionRequest:
        """
        Submeter requisição de atenção.

        Args:
            source_module: Módulo que requisita atenção
            content: Conteúdo da requisição
            priority: Prioridade (0-1)
            urgency: Urgência (0-1)

        Returns:
            AttentionRequest
        """
        request = AttentionRequest(
            request_id=str(uuid.uuid4()),
            source_module=source_module,
            priority=priority,
            urgency=urgency,
            content=content
        )

        # Inserir na fila baseado em prioridade + urgência
        self._insert_into_queue(request)

        self.total_requests += 1

        return request

    def _insert_into_queue(self, request: AttentionRequest):
        """Inserir na fila ordenada por prioridade"""
        # Score combinado: prioridade + urgência
        request_score = (request.priority + request.urgency) / 2.0

        # Inserir na posição correta (ordem decrescente de score)
        inserted = False
        for i, existing in enumerate(self.request_queue):
            existing_score = (existing.priority + existing.urgency) / 2.0
            if request_score > existing_score:
                self.request_queue.insert(i, request)
                inserted = True
                break

        if not inserted:
            self.request_queue.append(request)

    def route_attention(self, request: AttentionRequest) -> AttentionRoute:
        """
        Rotear atenção para módulos relevantes.

        Args:
            request: Requisição de atenção

        Returns:
            AttentionRoute
        """
        # Determinar módulos alvo baseado no conteúdo
        target_modules = self._determine_target_modules(request.content)

        # Calcular score de roteamento
        routing_score = self._calculate_routing_score(request, target_modules)

        route = AttentionRoute(
            route_id=str(uuid.uuid4()),
            request=request,
            target_modules=target_modules,
            routing_score=routing_score
        )

        self.active_routes.append(route)
        self.total_routes += 1

        # Update statistics
        self._update_routing_statistics(routing_score)

        return route

    def _determine_target_modules(self, content: str) -> List[str]:
        """Determinar módulos alvo"""
        targets = []
        content_lower = content.lower()

        # Keywords para diferentes módulos
        module_keywords = {
            "memory": ["remember", "recall", "memory", "past"],
            "reasoning": ["think", "reason", "logic", "why"],
            "planning": ["plan", "future", "goal", "strategy"],
            "emotion": ["feel", "emotion", "mood"],
            "executive": ["decide", "control", "manage"],
            "creativity": ["create", "imagine", "novel"]
        }

        for module, keywords in module_keywords.items():
            if any(kw in content_lower for kw in keywords):
                targets.append(module)

        # Sempre incluir módulos core
        if "executive" not in targets:
            targets.append("executive")

        return targets[:5]  # Limitar a 5 módulos

    def _calculate_routing_score(self, request: AttentionRequest,
                                targets: List[str]) -> float:
        """Calcular score de roteamento"""
        # Score baseado em:
        # 1. Número de módulos alvo
        # 2. Prioridade da requisição
        # 3. Urgência

        target_score = min(1.0, len(targets) / 5.0)
        combined_score = (request.priority + request.urgency + target_score) / 3.0

        return combined_score

    def allocate_attention(self, route: AttentionRoute,
                          total_attention: float = 1.0) -> List[AttentionAllocation]:
        """
        Alocar atenção aos módulos.

        Args:
            route: Rota de atenção
            total_attention: Total de atenção disponível

        Returns:
            Lista de alocações
        """
        allocations = []

        if not route.target_modules:
            return allocations

        # Dividir atenção proporcionalmente
        attention_per_module = total_attention / len(route.target_modules)

        for module in route.target_modules:
            allocation = AttentionAllocation(
                allocation_id=str(uuid.uuid4()),
                module=module,
                attention_amount=attention_per_module,
                duration=1.0  # Duração default
            )

            allocations.append(allocation)
            self.allocations.append(allocation)
            self.total_allocations += 1

        return allocations

    def process_next_request(self) -> Optional[AttentionRoute]:
        """Processar próxima requisição na fila"""
        if not self.request_queue:
            return None

        # Pegar requisição mais prioritária
        request = self.request_queue.pop(0)

        # Rotear atenção
        route = self.route_attention(request)

        # Alocar atenção
        self.allocate_attention(route)

        return route

    def _update_routing_statistics(self, score: float):
        """Atualizar estatísticas de roteamento"""
        if self.avg_routing_score == 0:
            self.avg_routing_score = score
        else:
            self.avg_routing_score = (self.avg_routing_score + score) / 2

    def get_statistics(self) -> Dict:
        """Estatísticas do Attention Routing System"""
        return {
            "total_requests": self.total_requests,
            "total_routes": self.total_routes,
            "total_allocations": self.total_allocations,
            "avg_routing_score": self.avg_routing_score,
            "queue_size": len(self.request_queue),
            "active_routes": len(self.active_routes)
        }
