import base64
import importlib
import inspect
import pickle
from pathlib import Path
import subprocess
import sys
import unittest
from types import SimpleNamespace

from core import constitutional_brain as legacy


# Pickles protocol 4 criados pela implementação legada na base 9f9d7ceb.
LEGACY_PICKLES = {
    "IdentityTransition": (
        "gASVEQEAAAAAAACMGWNvcmUuY29uc3RpdHV0aW9uYWxfYnJhaW6UjBJJZGVudGl0eVRyYW5zaXRpb26Uk5QpgZR9lCiMDXRyYW5zaXRpb25faWSUjBFsZWdhY3ktdHJhbnNpdGlvbpSMC3RpbWVfcGVyaW9klEc/9AAAAAAAAEdABAAAAAAAAIaUjA90cmFuc2l0aW9uX3R5cGWUjA50cmFuc2Zvcm1hdGlvbpSMDGtleV9tZW1vcmllc5RdlChLBEsJZYwOaWRlbnRpdHlfc2hpZnSUjBhkZWVwZW5pbmdfb2ZfY29ubmVjdGlvbnOUjAxpbXBhY3Rfc2NvcmWURz/oAAAAAAAAjAxjbHVzdGVyX3NpemWUSwJ1Yi4="
    ),
    "ReminiscenceBump": (
        "gASVxAAAAAAAAACMGWNvcmUuY29uc3RpdHV0aW9uYWxfYnJhaW6UjBBSZW1pbmlzY2VuY2VCdW1wlJOUKYGUfZQojAdidW1wX2lklIwLbGVnYWN5LWJ1bXCUjAlhZ2VfcmFuZ2WUSw9LFIaUjA5tZW1vcnlfZGVuc2l0eZRHP8mZmZmZmZqME3NlbGZfZGVmaW5pbmdfY291bnSUSwKMFGZvcm1hdGl2ZV9pbXBvcnRhbmNllEc/4AAAAAAAAIwKaXNfdHlwaWNhbJSIdWIu"
    ),
    "RealReminiscenceBumpClustering": (
        "gASVEAEAAAAAAACMGWNvcmUuY29uc3RpdHV0aW9uYWxfYnJhaW6UjB5SZWFsUmVtaW5pc2NlbmNlQnVtcENsdXN0ZXJpbmeUk5QpgZR9lCiMBm1lbW9yeZROjAluYXJyYXRpdmWUTowJZW1vdGlvbmFslE6MFGlkZW50aXR5X3RyYW5zaXRpb25zlF2UjBJyZW1pbmlzY2VuY2VfYnVtcHOUXZSMEXRlbXBvcmFsX2NsdXN0ZXJzlH2UjBp0b3RhbF90cmFuc2l0aW9uc19kZXRlY3RlZJRLAIwTYXZnX2NsdXN0ZXJfZGVuc2l0eZRHAAAAAAAAAACMFHNlbGZfYW5jaG9yaW5nX3Njb3JllEcAAAAAAAAAAHViLg=="
    ),
}


class ReminiscenceBumpExtractionContractTests(unittest.TestCase):
    def test_extracted_module_reexports_objects_with_resolvable_metadata(self):
        extracted = importlib.import_module("core.reminiscence_bump")
        for name in (
            "IdentityTransition",
            "ReminiscenceBump",
            "RealReminiscenceBumpClustering",
        ):
            with self.subTest(name=name):
                self.assertIs(getattr(extracted, name), getattr(legacy, name))
                self.assertEqual(getattr(extracted, name).__module__, extracted.__name__)
                self.assertIs(inspect.getmodule(getattr(extracted, name)), extracted)

    def test_public_methods_resolve_to_extracted_module_and_keep_legacy_pickle_lookup(self):
        for name in (
            "detect_identity_transition",
            "cluster_memories_temporally",
            "identify_reminiscence_bump",
            "anchor_self_to_transitions",
            "get_formative_periods",
            "get_statistics",
        ):
            with self.subTest(name=name):
                method = getattr(legacy.RealReminiscenceBumpClustering, name)
                self.assertEqual(method.__module__, "core.reminiscence_bump")
                self.assertIs(inspect.getmodule(method), importlib.import_module(method.__module__))
                self.assertIs(pickle.loads(pickle.dumps(method, protocol=4)), method)

                original_module = method.__module__
                method.__module__ = legacy.__name__
                try:
                    old_path_pickle = pickle.dumps(method, protocol=4)
                finally:
                    method.__module__ = original_module
                self.assertIs(pickle.loads(old_path_pickle), method)

    def test_extracted_module_imports_first_and_loads_an_old_pickle(self):
        encoded = LEGACY_PICKLES["IdentityTransition"]
        script = (
            "import base64, inspect, pickle, sys\n"
            "import core.reminiscence_bump as extracted\n"
            "assert 'core.constitutional_brain' not in sys.modules\n"
            "for obj in (extracted.IdentityTransition, extracted.ReminiscenceBump, "
            "extracted.RealReminiscenceBumpClustering, "
            "extracted.RealReminiscenceBumpClustering.get_statistics):\n"
            "    assert obj.__module__ == extracted.__name__\n"
            "    assert inspect.getmodule(obj) is extracted\n"
            f"value = pickle.loads(base64.b64decode({encoded!r}))\n"
            "import core.constitutional_brain as legacy\n"
            "assert extracted.IdentityTransition is legacy.IdentityTransition\n"
            "assert type(value) is legacy.IdentityTransition\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=Path(__file__).resolve().parent,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_pre_extraction_pickles_load_and_round_trip_via_the_legacy_path(self):
        expected_types = {
            "IdentityTransition": legacy.IdentityTransition,
            "ReminiscenceBump": legacy.ReminiscenceBump,
            "RealReminiscenceBumpClustering": legacy.RealReminiscenceBumpClustering,
        }
        for name, encoded in LEGACY_PICKLES.items():
            with self.subTest(name=name):
                value = pickle.loads(base64.b64decode(encoded))
                self.assertIs(type(value), expected_types[name])
                self.assertIs(type(pickle.loads(pickle.dumps(value, protocol=4))), expected_types[name])
        transition = pickle.loads(base64.b64decode(LEGACY_PICKLES["IdentityTransition"]))
        self.assertEqual(transition.key_memories, [4, 9])
        self.assertEqual(transition.time_period, (1.25, 2.5))
        bump = pickle.loads(base64.b64decode(LEGACY_PICKLES["ReminiscenceBump"]))
        self.assertEqual(bump.age_range, (15, 20))
        self.assertTrue(bump.is_typical)

    def test_constructor_signature_and_three_collaborators_remain_compatible(self):
        signature = inspect.signature(legacy.RealReminiscenceBumpClustering)
        self.assertEqual(list(signature.parameters), [
            "memory_system", "narrative_coherence", "emotional_weighting"
        ])
        self.assertEqual([p.default for p in signature.parameters.values()], [None, None, None])

        class NoRead:
            def __getattr__(self, name):
                raise AssertionError(f"collaborator unexpectedly read: {name}")

        memory = NoRead()
        narrative = SimpleNamespace(self_defining_memories={})
        emotional = NoRead()
        clustering = legacy.RealReminiscenceBumpClustering(memory, narrative, emotional)
        self.assertIs(clustering.memory, memory)
        self.assertIs(clustering.narrative, narrative)
        self.assertIs(clustering.emotional, emotional)
        self.assertIsNone(clustering.detect_identity_transition([1, 2, 3], (10.0, 20.0)))

    def test_transition_rejects_short_and_below_threshold_windows_without_mutation(self):
        all_defining = {memory_id: SimpleNamespace(themes=["agency"]) for memory_id in (1, 2)}
        clustering = legacy.RealReminiscenceBumpClustering(
            narrative_coherence=SimpleNamespace(self_defining_memories=all_defining)
        )
        for window in ([], [1], [1, 2]):
            with self.subTest(window=window):
                self.assertIsNone(clustering.detect_identity_transition(window, (0.0, 1.0)))
        ten_ids = list(range(10))
        below_threshold = {i: SimpleNamespace(themes=["agency"]) for i in ten_ids[:2]}
        clustering.narrative = SimpleNamespace(self_defining_memories=below_threshold)
        self.assertIsNone(clustering.detect_identity_transition(ten_ids, (1.0, 2.0)))
        self.assertEqual(clustering.identity_transitions, [])
        self.assertEqual(clustering.total_transitions_detected, 0)

    def test_transition_inclusive_gate_strict_classification_impact_and_mutable_inputs(self):
        cases = (
            (3, "consolidation", 0.45),
            (5, "consolidation", 0.75),
            (6, "transformation", 0.9),
            (7, "transformation", 1.0),
            (8, "formation", 1.0),
        )
        for count, expected_type, expected_impact in cases:
            with self.subTest(self_defining_count=count):
                memory_window = list(range(10))
                defining = {
                    memory_id: SimpleNamespace(themes=["agency"])
                    for memory_id in memory_window[:count]
                }
                clustering = legacy.RealReminiscenceBumpClustering(
                    narrative_coherence=SimpleNamespace(self_defining_memories=defining)
                )
                time_window = (100.0, 200.0)
                transition = clustering.detect_identity_transition(memory_window, time_window)
                self.assertIsNotNone(transition)
                self.assertEqual(transition.transition_type, expected_type)
                self.assertAlmostEqual(transition.impact_score, expected_impact)
                self.assertIs(transition.key_memories, memory_window)
                self.assertIs(transition.time_period, time_window)
                self.assertEqual(transition.cluster_size, 10)
                self.assertEqual(transition.identity_shift, "development_of_autonomy")
                self.assertEqual(clustering.total_transitions_detected, 1)
                self.assertEqual(clustering.identity_transitions, [transition])
                memory_window.append(99)
                self.assertEqual(transition.key_memories[-1], 99)
                self.assertEqual(transition.cluster_size, 10)

    def test_identity_shift_uses_dominant_theme_and_keeps_tied_theme_outcomes(self):
        defining = {
            1: SimpleNamespace(themes=["agency", "agency", "communion"]),
            2: SimpleNamespace(themes=["unmapped"]),
        }
        clustering = legacy.RealReminiscenceBumpClustering(
            narrative_coherence=SimpleNamespace(self_defining_memories=defining)
        )
        self.assertEqual(clustering._identify_identity_shift([1]), "development_of_autonomy")
        self.assertEqual(clustering._identify_identity_shift([2]), "identity_evolution")
        tied = SimpleNamespace(self_defining_memories={
            3: SimpleNamespace(themes=["agency", "communion"])
        })
        clustering.narrative = tied
        self.assertIn(
            clustering._identify_identity_shift([3]),
            {"development_of_autonomy", "deepening_of_connections"},
        )
        clustering.narrative = None
        self.assertEqual(clustering._identify_identity_shift([1]), "identity_development")

    def test_temporal_clusters_sort_stably_use_start_anchored_windows_and_keep_state_on_empty(self):
        clustering = legacy.RealReminiscenceBumpClustering()
        clusters = clustering.cluster_memories_temporally(
            [(4, 12.0), (2, 6.0), (1, 0.0), (3, 12.0), (5, 22.0)],
            window_size=10.0,
        )
        self.assertEqual(clusters, {"period_0": [1, 2], "period_1": [4, 3, 5]})
        self.assertIs(clustering.temporal_clusters, clusters)
        self.assertEqual(clustering.avg_cluster_density, 2.5)
        prior_state = clustering.temporal_clusters
        prior_density = clustering.avg_cluster_density
        self.assertEqual(clustering.cluster_memories_temporally([]), {})
        self.assertIs(clustering.temporal_clusters, prior_state)
        self.assertEqual(clustering.avg_cluster_density, prior_density)

    def test_bump_uses_five_year_buckets_stable_density_ties_and_accumulated_state(self):
        defining = {3: SimpleNamespace(themes=["agency"])}
        clustering = legacy.RealReminiscenceBumpClustering(
            narrative_coherence=SimpleNamespace(self_defining_memories=defining)
        )
        self.assertIsNone(clustering.identify_reminiscence_bump([]))
        self.assertEqual(clustering.reminiscence_bumps, [])
        bump = clustering.identify_reminiscence_bump(
            [(1, 15), (2, 40), (3, 16), (4, 41)]
        )
        self.assertEqual(bump.age_range, (15, 20))
        self.assertAlmostEqual(bump.memory_density, 0.2)
        self.assertEqual(bump.self_defining_count, 1)
        self.assertEqual(bump.formative_importance, 0.5)
        self.assertTrue(bump.is_typical)
        self.assertIs(clustering.reminiscence_bumps[0], bump)
        clustering.identify_reminiscence_bump([(5, 15)])
        self.assertEqual(len(clustering.reminiscence_bumps), 2)

    def test_typical_bump_bounds_apply_to_five_year_bucket_start_inclusively(self):
        for age, expected_range, expected_typical in (
            (9, (5, 10), False),
            (10, (10, 15), True),
            (30, (30, 35), True),
            (34, (30, 35), True),
            (35, (35, 40), False),
        ):
            with self.subTest(age=age):
                bump = legacy.RealReminiscenceBumpClustering().identify_reminiscence_bump(
                    [(1, age)]
                )
                self.assertEqual(bump.age_range, expected_range)
                self.assertEqual(bump.is_typical, expected_typical)

    def test_anchoring_formative_period_boundary_and_statistics_preserve_state(self):
        clustering = legacy.RealReminiscenceBumpClustering()
        clustering.identity_transitions = [
            legacy.IdentityTransition("a", (0.0, 1.0), "x", [], "x", 0.7, 0),
            legacy.IdentityTransition("b", (1.0, 2.0), "x", [], "x", 0.70001, 0),
            legacy.IdentityTransition("c", (2.0, 3.0), "x", [], "x", 0.9, 0),
            legacy.IdentityTransition("d", (3.0, 4.0), "x", [], "x", 0.2, 0),
        ]
        clustering.total_transitions_detected = 4
        clustering.identify_reminiscence_bump([(1, 15), (2, 16)])
        clustering.cluster_memories_temporally([(1, 0.0), (2, 20.0)], window_size=10.0)
        score = clustering.anchor_self_to_transitions()
        self.assertAlmostEqual(score, sum(t.impact_score for t in clustering.identity_transitions) / 4)
        self.assertEqual(
            [t.transition_id for t in clustering.get_formative_periods()], ["b", "c"]
        )
        self.assertEqual(clustering.get_statistics(), {
            "total_transitions_detected": 4,
            "reminiscence_bumps": 1,
            "temporal_clusters": 2,
            "avg_cluster_density": 1.0,
            "self_anchoring_score": score,
            "formative_periods": 2,
        })
        clustering.identity_transitions.clear()
        self.assertEqual(clustering.anchor_self_to_transitions(), 0.0)
        self.assertEqual(clustering.self_anchoring_score, score)


if __name__ == "__main__":
    unittest.main()
