"""Contrato: GlobalWorkspace recusa capacity inválido na construção.

Sonda na base ``5835a2f97fa4f4c4a522ef4ebe5dba4857ef011b``, CPython 3.11.18,
produção ainda a da base. ``max_pending`` já recusa bool, não-int e ``< 1``
com ``ValueError``. ``capacity`` é gravado sem guarda:

- ``1`` e ``2`` constroem; ``update_workspace`` preenche até a capacidade.
- ``0``, ``-1``, ``False`` e ``nan`` constroem; o workspace fica vazio.
- ``True``, ``1.5`` e ``inf`` constroem; um pendente de saliência 0.9 entra.
- ``-inf``, ``\"1\"`` e ``None`` constroem; ``update_workspace`` levanta
  ``TypeError`` tardio.

Hipóteses:
- H1: capacity inválido já era ``ValueError``
  ``capacity deve ser inteiro >= 1`` no ``__init__``. Falsifica se o
  construtor devolve instância ou se a mensagem é outra.
- H2: bool já era recusado, apesar de ser subclasse de ``int``. Falsifica
  se ``True`` ou ``False`` constroem.
- H3: ``0`` e negativo já eram recusados. Falsifica se constroem.
- H4: ``capacity=1`` e ``capacity=2`` preservam o caminho medido.
  Falsifica se passam a levantar ou se o workspace deixa de respeitar o
  teto.
"""
from __future__ import annotations

import unittest

from hypothesis import given, settings, strategies as st

from core.global_workspace import ConsciousContent, GlobalWorkspace

_MESSAGE = "capacity deve ser inteiro >= 1"
_BAD = (
    0,
    -1,
    True,
    False,
    1.5,
    float("nan"),
    float("inf"),
    "1",
    None,
)


def mk(salience, content_id):
    return ConsciousContent(
        content_id=content_id,
        content_type="t",
        content=content_id,
        salience=salience,
        source_module="m",
        timestamp=0.0,
    )


def ids(items):
    return [item.content_id for item in items]


class GlobalWorkspaceCapacityContractTests(unittest.TestCase):
    def test_capacity_one_keeps_single_winner(self):
        workspace = GlobalWorkspace(capacity=1)
        self.assertEqual(workspace.capacity, 1)
        workspace.submit_content(mk(0.5, "A"))
        workspace.submit_content(mk(0.9, "B"))
        workspace.update_workspace()
        self.assertEqual(ids(workspace.workspace), ["B"])
        self.assertEqual(ids(workspace.pending), ["A"])

    def test_capacity_two_keeps_two_contents(self):
        workspace = GlobalWorkspace(capacity=2)
        self.assertEqual(workspace.capacity, 2)
        workspace.submit_content(mk(0.5, "weak"))
        workspace.submit_content(mk(0.8, "strong"))
        workspace.update_workspace()
        self.assertEqual(set(ids(workspace.workspace)), {"strong", "weak"})
        self.assertEqual(workspace.pending, [])

    def test_invalid_capacity_is_rejected_at_construction(self):
        for bad in _BAD:
            with self.subTest(capacity=repr(bad)):
                with self.assertRaises(ValueError) as raised:
                    GlobalWorkspace(capacity=bad)
                self.assertEqual(str(raised.exception), _MESSAGE)

    @settings(max_examples=20, deadline=None)
    @given(st.integers(min_value=1, max_value=8))
    def test_generated_positive_int_capacity_constructs(self, capacity):
        workspace = GlobalWorkspace(capacity=capacity)
        self.assertEqual(workspace.capacity, capacity)
        for index in range(capacity + 1):
            workspace.submit_content(mk(0.4 + (index * 0.05), f"c{index}"))
        workspace.update_workspace()
        self.assertEqual(len(workspace.workspace), capacity)
        self.assertEqual(len(workspace.pending), 1)

    @settings(max_examples=20, deadline=None)
    @given(st.integers(max_value=0))
    def test_generated_non_positive_int_capacity_is_rejected(self, capacity):
        with self.assertRaises(ValueError) as raised:
            GlobalWorkspace(capacity=capacity)
        self.assertEqual(str(raised.exception), _MESSAGE)


if __name__ == "__main__":
    unittest.main()
