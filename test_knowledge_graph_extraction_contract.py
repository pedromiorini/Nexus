"""Caracterização dos comportamentos atuais nas lacunas do RealKnowledgeGraph.

Este arquivo registra o que a implementação observável faz na base testada;
registrar esse comportamento não o endossa como semântica desejável ou final.
"""

import sys
import os
import subprocess
import unittest
from unittest.mock import patch
from pathlib import Path

from core.constitutional_brain import RealKnowledgeGraph

ROOT = Path(__file__).resolve().parent

_STANDALONE_IMPORT = r"""
import json
import sys
import core.cognitivo.knowledge_graph as graph_module
loaded = sorted(name for name in sys.modules if name.startswith("core.cognitivo."))
print(json.dumps({"loaded": loaded, "module": graph_module.__name__}))
"""

_PACKAGE_EXPORTS = r"""
import json
import sys
import core.cognitivo as package
before = sorted(name for name in sys.modules if name.startswith("core.cognitivo."))
from core.cognitivo import Entity, QueryResult, RealKnowledgeGraph, Relation
from core.cognitivo import knowledge_graph
after = sorted(name for name in sys.modules if name.startswith("core.cognitivo."))
assert Entity is knowledge_graph.Entity
assert Relation is knowledge_graph.Relation
assert QueryResult is knowledge_graph.QueryResult
assert RealKnowledgeGraph is knowledge_graph.RealKnowledgeGraph
print(json.dumps({"before": before, "after": after, "exports": package.__all__}))
"""

_PACKAGE_MODULE = r"""
import json
import sys
import core.cognitivo as package
before = sorted(name for name in sys.modules if name.startswith("core.cognitivo."))
module = package.analogical_reasoning
after = sorted(name for name in sys.modules if name.startswith("core.cognitivo."))
assert module.__name__ == "core.cognitivo.analogical_reasoning"
print(json.dumps({"before": before, "after": after}))
"""


def make_graph(memory=None):
    """Constrói o grafo pelo fallback, sem exigir NetworkX no ambiente."""
    with patch.dict(sys.modules, {"networkx": None}):
        graph = RealKnowledgeGraph(hierarchical_memory=memory)
    return graph


def relation_keys(relations):
    return {
        (relation.source_id, relation.relation_type, relation.target_id)
        for relation in relations
    }


class KnowledgeGraphExtractionContractTests(unittest.TestCase):
    def test_graph_submodule_import_does_not_eagerly_load_cognitive_siblings(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        proc = subprocess.run(
            [sys.executable, "-c", _STANDALONE_IMPORT],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('"module": "core.cognitivo.knowledge_graph"', proc.stdout)
        self.assertIn('"loaded": ["core.cognitivo.knowledge_graph"]', proc.stdout)

    def test_package_facade_reexports_the_same_graph_objects(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        proc = subprocess.run(
            [sys.executable, "-c", _PACKAGE_EXPORTS],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('"before": []', proc.stdout)
        self.assertIn(
            '"after": ["core.cognitivo.knowledge_graph"]',
            proc.stdout,
        )
        self.assertIn('"RealKnowledgeGraph"', proc.stdout)

    def test_package_module_access_loads_only_the_requested_cognitive_module(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        proc = subprocess.run(
            [sys.executable, "-c", _PACKAGE_MODULE],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('"before": []', proc.stdout)
        self.assertIn(
            '"after": ["core.cognitivo.analogical_reasoning"]',
            proc.stdout,
        )

    def test_transitive_inference_returns_missing_two_edge_result_without_storing_it(self):
        graph = make_graph()
        graph.add_relation("leaf", "part_of", "branch")
        graph.add_relation("branch", "part_of", "tree")
        relation_count = graph.total_relations

        inferred = graph.infer_transitive_relations("part_of")

        self.assertEqual(len(inferred), 1)
        self.assertEqual((inferred[0].source_id, inferred[0].target_id), ("leaf", "tree"))
        self.assertTrue(inferred[0].properties["inferred"])
        self.assertEqual(graph.total_relations, relation_count)
        self.assertEqual(len(graph.find_relations(source_id="leaf")), 1)

    def test_text_extraction_returns_counts_and_adds_lowercased_example_patterns(self):
        graph = make_graph()

        result = graph.extract_and_add_from_text(
            "Alice is a person. Rain causes floods. Wind cause damage."
        )

        self.assertEqual(result, {"entities_added": 1, "relations_added": 2})
        entity = graph.find_entity("alice")
        self.assertIsNotNone(entity)
        self.assertEqual(entity.type, "person")
        self.assertEqual(
            relation_keys(graph.find_relations()),
            {
                ("rain", "causes", "floods"),
                ("wind", "causes", "damage"),
            },
        )

    def test_conflict_resolution_returns_current_entry_and_none_for_unknown_id(self):
        graph = make_graph()
        current = graph.add_entity("known", "person", confidence=0.4)

        self.assertIs(graph.resolve_conflicts("known"), current)
        self.assertIsNone(graph.resolve_conflicts("missing"))

    def test_rag_query_delegates_to_injected_memory_and_combines_one_graph_match(self):
        class MemoryStub:
            def __init__(self):
                self.calls = []
                self.results = [{"content": "memory hit", "similarity": 0.8}]

            def retrieve(self, query, limit):
                self.calls.append((query, limit))
                return self.results

        memory = MemoryStub()
        graph = make_graph(memory=memory)
        entity = graph.add_entity("curitiba", "place", confidence=0.9)

        result = graph.rag_query("CURITIBA", top_k=3)

        self.assertEqual(memory.calls, [("CURITIBA", 3)])
        self.assertEqual(result["graph_entities"], [entity])
        self.assertEqual(result["memory_results"], memory.results)
        self.assertEqual(
            result["combined_context"],
            "[KG] curitiba (place)\n[MEM] memory hit",
        )
        self.assertEqual(graph.total_queries, 1)

    def test_find_relations_applies_nonempty_source_type_and_target_filters(self):
        graph = make_graph()
        graph.add_relation("alice", "lives_in", "curitiba")
        graph.add_relation("alice", "works_at", "clinic")
        graph.add_relation("bob", "lives_in", "curitiba")
        graph.add_relation("alice", "lives_in", "sao-paulo")

        self.assertEqual(
            relation_keys(graph.find_relations(source_id="alice")),
            {
                ("alice", "lives_in", "curitiba"),
                ("alice", "works_at", "clinic"),
                ("alice", "lives_in", "sao-paulo"),
            },
        )
        self.assertEqual(
            relation_keys(graph.find_relations(relation_type="lives_in")),
            {
                ("alice", "lives_in", "curitiba"),
                ("bob", "lives_in", "curitiba"),
                ("alice", "lives_in", "sao-paulo"),
            },
        )
        self.assertEqual(
            relation_keys(graph.find_relations(target_id="curitiba")),
            {
                ("alice", "lives_in", "curitiba"),
                ("bob", "lives_in", "curitiba"),
            },
        )
        self.assertEqual(
            relation_keys(
                graph.find_relations(
                    source_id="alice",
                    relation_type="lives_in",
                    target_id="curitiba",
                )
            ),
            {("alice", "lives_in", "curitiba")},
        )
        self.assertEqual(
            graph.find_relations(
                source_id="nobody",
                relation_type="lives_in",
                target_id="curitiba",
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
