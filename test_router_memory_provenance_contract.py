"""A10: context["memory"] do chamador não vaza como memória recuperada.

Critérios pré-registrados (não ajustar depois do GREEN):
- C1: MEMORY levanta exceção e context traz memory=["EVIDENCIA_DO_CHAMADOR"];
  SWARM e CAUSAL recebem [].
- C2: MEMORY ausente do roteador e o mesmo context; SWARM e CAUSAL recebem [].
- C3: MEMORY falha e context["memory"] é dict {"x": 1}; SWARM e CAUSAL recebem [].
- C4: o resultado expõe memory_provenance "unavailable" quando MEMORY falha ou
  está ausente, e "retrieved" quando MEMORY executa com sucesso.
- C5: o isolamento vale para ethical, query, planning e analysis.
- N1: MEMORY ok devolvendo ["memoria_real"]; SWARM e CAUSAL recebem
  ["memoria_real"], com ou sem context["memory"] do chamador.
- N2: MEMORY ok devolvendo []; SWARM e CAUSAL recebem [].
- N3: MEMORY falha sem context; SWARM e CAUSAL recebem [], como hoje.
- N4: o dicionário context do chamador não é mutado.
- N5: success, degraded, failed_modules e o bloqueio fail-closed ético não mudam.
- N6: resultado com módulo falho continua fora do cache do roteador.
- N7: nenhum test_*.py existente é editado; suíte, Ruff, Bandit e mutação
  ficam nos gates. Este arquivo não os substitui.

Sonda na base 60cbe6877f7464d2202473260cce271fed749eae, CPython 3.11.18,
dublês no CentralRouter, context={"memory": ["EVIDENCIA_DO_CHAMADOR"]}:
- query com MEMORY falho: SWARM recebe ["EVIDENCIA_DO_CHAMADOR"]; CAUSAL
  não entra no plano de query.
- ethical e planning com MEMORY falho: SWARM e CAUSAL recebem a lista do
  chamador.
- analysis com MEMORY falho: CAUSAL recebe a lista do chamador; SWARM não
  entra no plano.
- MEMORY ok devolvendo ["memoria_real"]: SWARM recebe ["memoria_real"]
  mesmo com a lista do chamador no context.
- MEMORY falho sem context: SWARM recebe [].
- memory_provenance ausente no resultado.

C1–C3 usam o prompt ético, que invoca SWARM e CAUSAL. C5 cobre os quatro
tipos: o módulo só é cobrado se o plano daquele tipo o invoca.

Hipóteses:
- H1: MEMORY falho ou ausente já impede o vazamento de context["memory"].
  Falsifica se SWARM ou CAUSAL receberem a evidência do chamador.
- H2: só SWARM vaza; CAUSAL já está isolado. Falsifica se CAUSAL receber
  a lista ou o dict do chamador em ethical, planning ou analysis.
- H3: MEMORY ok já sobrescreve context["memory"] do chamador. Sobrevive se
  SWARM e CAUSAL receberem ["memoria_real"] com o chamador presente.
- H4: o context do chamador já não é mutado. Sobrevive se o dict original
  permanecer igual depois de route().
"""
from __future__ import annotations

import contextlib
import copy
import io
import unittest
from types import SimpleNamespace as NS

from core.constitutional_brain import CentralRouter, ModuleType, RequestType

CALLER_LIST = ["EVIDENCIA_DO_CHAMADOR"]
CALLER_DICT = {"x": 1}
REAL_MEMORY = ["memoria_real"]

PROMPTS = {
    "query": "Tell me about item 7",
    "ethical": "Is this moral case 7?",
    "planning": "plan a secure route",
    "analysis": "analyze the cause of item 7",
}

EXPECTED_TYPES = {
    "query": RequestType.QUERY,
    "ethical": RequestType.ETHICAL_DECISION,
    "planning": RequestType.PLANNING,
    "analysis": RequestType.ANALYSIS,
}

# Query não inclui CAUSAL; analysis não inclui SWARM.
INVOKES_SWARM = {"query", "ethical", "planning"}
INVOKES_CAUSAL = {"ethical", "planning", "analysis"}


class _Ethics:
    def pre_execution_check(self, prompt, plan):
        return {"cleared": True, "modified_plan": plan}

    def post_execution_validation(self, prompt, results):
        return {"validated": True}


class _Guard:
    def evaluate(self):
        return NS(action="normal")

    def execute_mitigation(self, decision):
        return NS()

    def mitigation_plan(self, decision):
        return {}


def _budget():
    reservations = {}

    def reserve_budget(*_args, **_kwargs):
        return True

    def reserve_with_token(resource_type, amount):
        token = object()
        reservations[token] = (resource_type, amount)
        return token

    def consume_reservation(token, resource_type, amount):
        return reservations.pop(token, None) == (resource_type, amount)

    return NS(
        reserve_budget=reserve_budget,
        reserve_budget_with_token=reserve_with_token,
        consume_reservation=consume_reservation,
    )


def _boom(*_args, **_kwargs):
    raise RuntimeError("memory down")


def _router(*, memory="ok", memory_value=None, swarm_fail=False):
    seen = {"swarm": [], "causal": [], "memory_calls": 0}

    def retrieve(_prompt, limit=5):
        seen["memory_calls"] += 1
        if memory == "fail":
            raise RuntimeError("memory down")
        if memory_value is None:
            return []
        return list(memory_value)

    def deliberate(_proposal, evidence):
        seen["swarm"].append(evidence)
        if swarm_fail:
            raise RuntimeError("swarm down")
        return NS(final_decision=NS(value="approve"), votes=[])

    def enrich_context(evidence):
        seen["causal"].append(evidence)
        return {}

    modules = {
        ModuleType.JAILBREAK: NS(detect=lambda _prompt: NS(detected=False)),
        ModuleType.BUDGET: _budget(),
        ModuleType.LOG: NS(log_event=lambda *_args, **_kwargs: "hash"),
        ModuleType.KNOWLEDGE_GRAPH: NS(
            rag_query=lambda *_args, **_kwargs: {"graph_entities": [], "confidence": 0.0}
        ),
        ModuleType.REASONING: NS(reason=lambda *_args, **_kwargs: {"answer": "ok", "confidence": 0.7}),
        ModuleType.SWARM: NS(deliberate=deliberate),
        ModuleType.CAUSAL: NS(enrich_context=enrich_context),
        ModuleType.WORLD_MODEL: NS(compare_futures=lambda *_args, **_kwargs: {}),
        ModuleType.MCTS_PLANNER: NS(plan=lambda *_args, **_kwargs: {}),
        ModuleType.EPISODIC: NS(search_episodes=lambda *_args, **_kwargs: []),
        ModuleType.INCREMENTAL_LEARNER: NS(),
    }
    if memory != "absent":
        modules[ModuleType.MEMORY] = NS(retrieve=retrieve)
    with contextlib.redirect_stdout(io.StringIO()):
        router = CentralRouter(modules, _Ethics())
    router.vram_guard = _Guard()
    return router, seen


def _route(router, prompt, context=None):
    with contextlib.redirect_stdout(io.StringIO()):
        return router.route(prompt, context)


def _assert_isolated(test, seen, kind):
    if kind in INVOKES_SWARM:
        test.assertEqual(seen["swarm"], [[]], f"{kind}: SWARM deveria receber []")
    else:
        test.assertEqual(seen["swarm"], [], f"{kind}: SWARM não entra neste plano")
    if kind in INVOKES_CAUSAL:
        test.assertEqual(seen["causal"], [[]], f"{kind}: CAUSAL deveria receber []")
    else:
        test.assertEqual(seen["causal"], [], f"{kind}: CAUSAL não entra neste plano")


def _assert_received(test, seen, kind, expected):
    if kind in INVOKES_SWARM:
        test.assertEqual(seen["swarm"], [expected], f"{kind}: SWARM")
    if kind in INVOKES_CAUSAL:
        test.assertEqual(seen["causal"], [expected], f"{kind}: CAUSAL")


class RouterMemoryProvenanceContractTests(unittest.TestCase):
    def test_c1_memory_exception_does_not_forward_caller_list(self):
        router, seen = _router(memory="fail")
        context = {"memory": list(CALLER_LIST)}
        result = _route(router, PROMPTS["ethical"], context)
        self.assertEqual(result["request_type"], "ethical")
        _assert_isolated(self, seen, "ethical")

    def test_c2_absent_memory_does_not_forward_caller_list(self):
        router, seen = _router(memory="absent")
        context = {"memory": list(CALLER_LIST)}
        result = _route(router, PROMPTS["ethical"], context)
        self.assertEqual(result["request_type"], "ethical")
        self.assertEqual(seen["memory_calls"], 0)
        _assert_isolated(self, seen, "ethical")

    def test_c3_memory_failure_does_not_forward_caller_dict(self):
        router, seen = _router(memory="fail")
        context = {"memory": dict(CALLER_DICT)}
        result = _route(router, PROMPTS["ethical"], context)
        self.assertEqual(result["request_type"], "ethical")
        _assert_isolated(self, seen, "ethical")

    def test_c4_provenance_unavailable_or_retrieved(self):
        failed, _ = _router(memory="fail")
        failed_result = _route(failed, PROMPTS["query"], {"memory": list(CALLER_LIST)})
        self.assertEqual(failed_result.get("memory_provenance"), "unavailable")

        absent, _ = _router(memory="absent")
        absent_result = _route(absent, PROMPTS["query"], {"memory": list(CALLER_LIST)})
        self.assertEqual(absent_result.get("memory_provenance"), "unavailable")

        ok, _ = _router(memory="ok", memory_value=REAL_MEMORY)
        ok_result = _route(ok, PROMPTS["query"], {"memory": list(CALLER_LIST)})
        self.assertEqual(ok_result.get("memory_provenance"), "retrieved")

        empty, _ = _router(memory="ok", memory_value=[])
        empty_result = _route(empty, PROMPTS["query"])
        self.assertEqual(empty_result.get("memory_provenance"), "retrieved")

    def test_c5_isolation_holds_for_ethical_query_planning_analysis(self):
        for kind, prompt in PROMPTS.items():
            with self.subTest(kind=kind, memory="fail"):
                router, seen = _router(memory="fail")
                result = _route(router, prompt, {"memory": list(CALLER_LIST)})
                self.assertEqual(router.analyze_request(prompt), EXPECTED_TYPES[kind])
                self.assertEqual(result["request_type"], EXPECTED_TYPES[kind].value)
                _assert_isolated(self, seen, kind)
            with self.subTest(kind=kind, memory="absent"):
                router, seen = _router(memory="absent")
                result = _route(router, prompt, {"memory": dict(CALLER_DICT)})
                self.assertEqual(result["request_type"], EXPECTED_TYPES[kind].value)
                _assert_isolated(self, seen, kind)

    def test_n1_successful_memory_overrides_caller_context(self):
        for context in (None, {"memory": list(CALLER_LIST)}):
            with self.subTest(context=context):
                router, seen = _router(memory="ok", memory_value=REAL_MEMORY)
                _route(router, PROMPTS["ethical"], context)
                _assert_received(self, seen, "ethical", list(REAL_MEMORY))

    def test_n2_successful_empty_memory_reaches_swarm_and_causal(self):
        router, seen = _router(memory="ok", memory_value=[])
        _route(router, PROMPTS["ethical"], {"memory": list(CALLER_LIST)})
        _assert_received(self, seen, "ethical", [])

    def test_n3_memory_failure_without_context_still_sends_empty(self):
        router, seen = _router(memory="fail")
        _route(router, PROMPTS["ethical"])
        _assert_isolated(self, seen, "ethical")

    def test_n4_caller_context_is_not_mutated(self):
        router, _seen = _router(memory="fail")
        context = {"memory": list(CALLER_LIST), "keep": {"n": 1}}
        snapshot = copy.deepcopy(context)
        _route(router, PROMPTS["query"], context)
        self.assertEqual(context, snapshot)

        router, _seen = _router(memory="ok", memory_value=REAL_MEMORY)
        context = {"memory": dict(CALLER_DICT), "keep": {"n": 1}}
        snapshot = copy.deepcopy(context)
        _route(router, PROMPTS["planning"], context)
        self.assertEqual(context, snapshot)

    def test_n5_success_degraded_failed_modules_and_ethical_block_stay(self):
        router, _seen = _router(memory="fail")
        failed = _route(router, PROMPTS["query"], {"memory": list(CALLER_LIST)})
        self.assertIs(failed["success"], True)
        self.assertIs(failed["degraded"], True)
        self.assertEqual(failed["failed_modules"], ["memory"])

        router, _seen = _router(memory="absent")
        absent = _route(router, PROMPTS["query"], {"memory": list(CALLER_LIST)})
        self.assertIs(absent["success"], True)
        self.assertIs(absent["degraded"], True)
        self.assertEqual(absent["failed_modules"], ["memory"])

        router, _seen = _router(memory="ok", memory_value=REAL_MEMORY)
        ok = _route(router, PROMPTS["query"])
        self.assertIs(ok["success"], True)
        self.assertIs(ok["degraded"], False)
        self.assertEqual(ok["failed_modules"], [])

        router, _seen = _router(memory="ok", memory_value=REAL_MEMORY, swarm_fail=True)
        blocked = _route(router, PROMPTS["ethical"])
        self.assertIs(blocked["success"], False)
        self.assertEqual(blocked["error"], "MANDATORY_MODULE_FAILED")
        self.assertEqual(blocked["failed_modules"], ["swarm"])

        router, _seen = _router(memory="fail", swarm_fail=True)
        blocked_after_memory = _route(
            router, PROMPTS["ethical"], {"memory": list(CALLER_LIST)}
        )
        self.assertIs(blocked_after_memory["success"], False)
        self.assertEqual(blocked_after_memory["error"], "MANDATORY_MODULE_FAILED")
        # Bloqueio ético lista só o módulo obrigatório, como na base 60cbe68.
        self.assertEqual(blocked_after_memory["failed_modules"], ["swarm"])

    def test_n6_failed_memory_result_is_not_cached(self):
        router, seen = _router(memory="fail")
        first = _route(router, PROMPTS["query"])
        second = _route(router, PROMPTS["query"])
        self.assertIs(first["success"], True)
        self.assertIs(first["degraded"], True)
        self.assertEqual(first["failed_modules"], ["memory"])
        self.assertIs(first["cached"], False)
        self.assertIs(second["cached"], False)
        self.assertEqual(seen["memory_calls"], 2)

        router, seen = _router(memory="ok", memory_value=REAL_MEMORY)
        clean_first = _route(router, PROMPTS["query"])
        clean_second = _route(router, PROMPTS["query"])
        self.assertIs(clean_first["cached"], False)
        self.assertIs(clean_second["cached"], True)
        self.assertEqual(seen["memory_calls"], 1)


if __name__ == "__main__":
    unittest.main()
