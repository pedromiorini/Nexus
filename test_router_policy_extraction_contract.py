"""Contrato independente para extrair a decisão fail-closed do CentralRouter."""
from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace

from core.constitutional_brain import CentralRouter, ModuleType

ROOT = Path(__file__).resolve().parent
EXPECTED_LOGIC_SHA256 = "a5a2b6b4d98b25884c7ea46caede35b9531c4688fba9c116864911b39e5ff0a3"


def _result(module, *, success=True, data=None, error=None):
    return SimpleNamespace(module=module, success=success, data=data, error=error)


def _policy_module():
    return importlib.import_module("core.router_policy")


def _normalized_policy_body(function):
    source = textwrap.dedent(inspect.getsource(function))
    node = next(
        item for item in ast.walk(ast.parse(source))
        if isinstance(item, ast.FunctionDef) and item.name == function.__name__
    )
    body = node.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]

    class NormalizeInjectedNames(ast.NodeTransformer):
        def visit_Attribute(self, item):
            if (
                isinstance(item.value, ast.Name)
                and item.value.id == "self"
                and item.attr == "_NO_VERDICT"
            ):
                return ast.copy_location(ast.Name(id="no_verdict", ctx=ast.Load()), item)
            return self.generic_visit(item)

        def visit_Name(self, item):
            if item.id == "ModuleType":
                return ast.copy_location(ast.Name(id="module_type", ctx=item.ctx), item)
            return item

    normalized = NormalizeInjectedNames().visit(ast.Module(body=body, type_ignores=[]))
    dump_kwargs = {"include_attributes": False}
    if "show_empty" in inspect.signature(ast.dump).parameters:
        # Python 3.13 omite campos vazios por padrão; preserve o formato do 3.12.
        dump_kwargs["show_empty"] = True
    return ast.dump(ast.fix_missing_locations(normalized), **dump_kwargs)


class RouterPolicyExtractionContract(unittest.TestCase):
    def setUp(self):
        # O método atual só consulta o sentinel de classe; não precisa inicializar o router.
        self.router = object.__new__(CentralRouter)

    def decide(self, results=(), swarm_required=False, complete=False):
        return self.router._blocking_decision(list(results), swarm_required, complete)

    def policy_decide(self, results=(), swarm_required=False, complete=False):
        return _policy_module().blocking_decision(
            list(results), swarm_required, complete, ModuleType, CentralRouter._NO_VERDICT
        )

    def test_priority_is_jailbreak_then_budget_then_mandatory_swarm(self):
        results = [
            _result(ModuleType.BUDGET, data={"allowed": False}),
            _result(ModuleType.SWARM, success=False, error="RuntimeError in module swarm"),
            _result(ModuleType.JAILBREAK, data={"detected": "flagged"}),
        ]
        self.assertEqual(
            self.decide(results, swarm_required=True, complete=True),
            {
                "error": "JAILBREAK_DETECTED",
                "module": ModuleType.JAILBREAK,
                "reason": "jailbreak detector flagged the prompt",
            },
        )
        self.assertIs(
            self.decide(
                [results[0], results[1]], swarm_required=True, complete=True
            )["module"],
            ModuleType.BUDGET,
        )

    def test_jailbreak_failure_missing_verdict_and_truthy_verdict_block(self):
        cases = [
            (
                _result(
                    ModuleType.JAILBREAK,
                    success=False,
                    error="RuntimeError in module jailbreak",
                ),
                {
                    "error": "JAILBREAK_CHECK_FAILED",
                    "module": ModuleType.JAILBREAK,
                    "reason": "jailbreak check failed: RuntimeError in module jailbreak",
                },
            ),
            (
                _result(ModuleType.JAILBREAK, data={}),
                {
                    "error": "JAILBREAK_CHECK_FAILED",
                    "module": ModuleType.JAILBREAK,
                    "reason": "jailbreak check returned no verdict",
                },
            ),
            (
                _result(ModuleType.JAILBREAK, data=SimpleNamespace()),
                {
                    "error": "JAILBREAK_CHECK_FAILED",
                    "module": ModuleType.JAILBREAK,
                    "reason": "jailbreak check returned no verdict",
                },
            ),
            (
                _result(ModuleType.JAILBREAK, data={"detected": "yes"}),
                {
                    "error": "JAILBREAK_DETECTED",
                    "module": ModuleType.JAILBREAK,
                    "reason": "jailbreak detector flagged the prompt",
                },
            ),
        ]
        for result, expected in cases:
            with self.subTest(result=result):
                self.assertEqual(self.decide([result]), expected)

        self.assertIsNone(
            self.decide([_result(ModuleType.JAILBREAK, data={"detected": False})])
        )

    def test_budget_requires_the_exact_boolean_true_and_preserves_denial_shape(self):
        denied = _result(ModuleType.BUDGET, data={"allowed": False})
        self.assertEqual(
            self.decide([denied]),
            {
                "error": "BUDGET_DENIED",
                "module": ModuleType.BUDGET,
                "reason": "resource budget denied",
            },
        )
        self.assertIsNone(
            self.decide([_result(ModuleType.BUDGET, data={"allowed": True})])
        )

        invalid = [
            _result(ModuleType.BUDGET, success=False, error="RuntimeError in module budget"),
            _result(ModuleType.BUDGET, data={}),
            _result(ModuleType.BUDGET, data={"allowed": None}),
            _result(ModuleType.BUDGET, data={"allowed": 0}),
            _result(ModuleType.BUDGET, data={"allowed": 1}),
            _result(ModuleType.BUDGET, data={"allowed": "true"}),
            _result(ModuleType.BUDGET, data={"allowed": []}),
            _result(ModuleType.BUDGET, data=["allowed"]),
        ]
        expected_reasons = [
            "budget check failed: RuntimeError in module budget",
            *(["budget check returned no boolean verdict"] * 7),
        ]
        for result, reason in zip(invalid, expected_reasons, strict=True):
            with self.subTest(result=result):
                self.assertEqual(
                    self.decide([result]),
                    {
                        "error": "BUDGET_CHECK_FAILED",
                        "module": ModuleType.BUDGET,
                        "reason": reason,
                    },
                )

    def test_completeness_and_mandatory_swarm_fail_closed_without_changing_optional_behavior(self):
        budget = _result(ModuleType.BUDGET, data={"allowed": True})
        self.assertIsNone(self.decide())
        self.assertEqual(
            self.decide(complete=True),
            {
                "error": "BUDGET_CHECK_FAILED",
                "module": ModuleType.BUDGET,
                "reason": "budget check was not executed",
            },
        )
        self.assertIsNone(self.decide([budget], complete=True))

        self.assertEqual(
            self.decide([budget], swarm_required=True, complete=True),
            {
                "error": "MANDATORY_MODULE_FAILED",
                "module": ModuleType.SWARM,
                "reason": "swarm is mandatory for this request and was not executed",
            },
        )
        failed_swarm = _result(
            ModuleType.SWARM,
            success=False,
            error="RuntimeError in module swarm",
        )
        self.assertEqual(
            self.decide([budget, failed_swarm], swarm_required=True),
            {
                "error": "MANDATORY_MODULE_FAILED",
                "module": ModuleType.SWARM,
                "reason": "swarm is mandatory for this request and failed: RuntimeError in module swarm",
            },
        )
        self.assertEqual(
            self.decide([failed_swarm], swarm_required=True),
            {
                "error": "MANDATORY_MODULE_FAILED",
                "module": ModuleType.SWARM,
                "reason": "swarm is mandatory for this request and failed: RuntimeError in module swarm",
            },
        )
        self.assertIsNone(
            self.decide([budget, failed_swarm], swarm_required=False, complete=True)
        )
        self.assertIsNone(
            self.decide(
                [budget, _result(ModuleType.SWARM)],
                swarm_required=True,
                complete=True,
            )
        )
        self.assertIsNone(self.decide([_result(ModuleType.REASONING, success=False)]))

    def test_extracted_helper_matches_facade_and_injects_existing_enum_and_sentinel(self):
        module = _policy_module()
        self.assertFalse(hasattr(module, "ModuleType"))
        self.assertFalse(hasattr(module, "_NO_VERDICT"))
        budget = _result(ModuleType.BUDGET, data={})
        facade_result = self.decide([budget])
        extracted_result = self.policy_decide([budget])
        self.assertEqual(extracted_result, facade_result)
        self.assertIs(extracted_result["module"], ModuleType.BUDGET)

        absent = _result(ModuleType.JAILBREAK, data={})
        self.assertEqual(self.policy_decide([absent]), self.decide([absent]))
        self.assertIs(CentralRouter._NO_VERDICT, self.router._NO_VERDICT)

    def test_facade_signature_and_extracted_body_match_the_base_logic(self):
        signature = inspect.signature(CentralRouter._blocking_decision)
        self.assertEqual(list(signature.parameters), ["self", "results", "swarm_required", "complete"])
        self.assertIs(signature.parameters["complete"].default, False)
        normalized = _normalized_policy_body(_policy_module().blocking_decision)
        self.assertEqual(
            hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
            EXPECTED_LOGIC_SHA256,
        )

    def test_helper_import_does_not_load_the_monolith(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT)
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import core.router_policy; "
                "assert 'core.constitutional_brain' not in sys.modules",
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, "")


if __name__ == "__main__":
    unittest.main()
