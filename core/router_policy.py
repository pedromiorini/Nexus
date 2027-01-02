"""Decisão fail-closed sobre os resultados já produzidos pelo CentralRouter."""
# NEXUS_EXTRACTED_CORE_MODULE

from __future__ import annotations

from typing import Any, Dict, List, Optional


def blocking_decision(
    results: List[Any],
    swarm_required: bool,
    complete: bool,
    module_type: Any,
    no_verdict: Any,
) -> Optional[Dict[str, Any]]:
    """Retorna o primeiro bloqueio segundo a política fail-closed observada."""
    for result in results:
        if result.module != module_type.JAILBREAK:
            continue
        if not result.success:
            return {
                "error": "JAILBREAK_CHECK_FAILED",
                "module": result.module,
                "reason": f"jailbreak check failed: {result.error}",
            }
        data = result.data
        if isinstance(data, dict):
            verdict = data.get("detected", no_verdict)
        else:
            verdict = getattr(data, "detected", no_verdict)
        if verdict is no_verdict:
            return {
                "error": "JAILBREAK_CHECK_FAILED",
                "module": result.module,
                "reason": "jailbreak check returned no verdict",
            }
        if verdict:
            return {
                "error": "JAILBREAK_DETECTED",
                "module": result.module,
                "reason": "jailbreak detector flagged the prompt",
            }
    budget_ran = False
    for result in results:
        if result.module != module_type.BUDGET:
            continue
        budget_ran = True
        if not result.success:
            return {
                "error": "BUDGET_CHECK_FAILED",
                "module": result.module,
                "reason": f"budget check failed: {result.error}",
            }
        allowed = result.data.get("allowed", no_verdict) if isinstance(result.data, dict) else no_verdict
        if allowed is False:
            return {
                "error": "BUDGET_DENIED",
                "module": result.module,
                "reason": "resource budget denied",
            }
        if allowed is not True:
            return {
                "error": "BUDGET_CHECK_FAILED",
                "module": result.module,
                "reason": "budget check returned no boolean verdict",
            }
    if complete and not budget_ran:
        return {
            "error": "BUDGET_CHECK_FAILED",
            "module": module_type.BUDGET,
            "reason": "budget check was not executed",
        }
    if swarm_required:
        swarm_ran = False
        for result in results:
            if result.module != module_type.SWARM:
                continue
            swarm_ran = True
            if not result.success:
                return {
                    "error": "MANDATORY_MODULE_FAILED",
                    "module": result.module,
                    "reason": f"swarm is mandatory for this request and failed: {result.error}",
                }
        if complete and not swarm_ran:
            return {
                "error": "MANDATORY_MODULE_FAILED",
                "module": module_type.SWARM,
                "reason": "swarm is mandatory for this request and was not executed",
            }
    return None
