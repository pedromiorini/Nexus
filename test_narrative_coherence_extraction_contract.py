"""Contracts for extracting narrative coherence without changing its legacy behavior."""
import importlib
import inspect
import os
import pickle
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID

import core.constitutional_brain as legacy


ROOT = Path(__file__).resolve().parent
EXTRACTED_MODULE = "core.cognitivo.narrative_coherence"
PUBLIC_NAMES = (
    "SelfDefiningMemory",
    "LifeChapter",
    "RealNarrativeCoherenceLayer",
)


def make_layer(*args, **kwargs):
    output = StringIO()
    with redirect_stdout(output):
        layer = legacy.RealNarrativeCoherenceLayer(*args, **kwargs)
    return layer, output.getvalue()


class NarrativeCoherenceExtractionContractTests(unittest.TestCase):
    def test_legacy_symbols_are_identical_to_extracted_and_package_exports(self):
        extracted = importlib.import_module(EXTRACTED_MODULE)
        package = importlib.import_module("core.cognitivo")

        self.assertTrue(set(PUBLIC_NAMES).issubset(set(package.__all__)))
        for name in PUBLIC_NAMES:
            with self.subTest(name=name):
                value = getattr(extracted, name)
                self.assertIs(getattr(legacy, name), value)
                self.assertIs(getattr(package, name), value)
                self.assertEqual(value.__module__, "core.constitutional_brain")

    def test_extracted_classes_and_values_round_trip_through_legacy_pickle_path(self):
        extracted = importlib.import_module(EXTRACTED_MODULE)
        values = [getattr(extracted, name) for name in PUBLIC_NAMES]
        values.extend(
            [
                extracted.SelfDefiningMemory(
                    memory_id=8,
                    event_description="I became a teacher",
                    personal_meaning="A turning point",
                    identity_relevance=0.6,
                    emotional_intensity=0.5,
                    life_period="adulthood",
                    themes=["agency"],
                    timestamp=42.0,
                ),
                extracted.LifeChapter(
                    chapter_id="chapter-8",
                    title="A new beginning",
                    time_period=(10.0, 20.0),
                    key_memories=[8],
                    central_theme="agency",
                    emotional_tone="positive",
                    identity_impact=0.8,
                ),
                make_layer()[0],
            ]
        )

        for value in values:
            with self.subTest(value_type=type(value).__name__):
                payload = pickle.dumps(value)
                self.assertIn(b"core.constitutional_brain", payload)
                restored = pickle.loads(payload)
                self.assertIs(type(restored), type(value))
                if isinstance(value, (extracted.SelfDefiningMemory, extracted.LifeChapter)):
                    self.assertEqual(restored, value)
                elif not isinstance(value, type):
                    self.assertEqual(restored.__dict__, value.__dict__)

    def test_isolated_extracted_import_does_not_load_the_monolith(self):
        code = """
import sys
import core.cognitivo.narrative_coherence as extracted
assert 'core.constitutional_brain' not in sys.modules
from core.cognitivo import RealNarrativeCoherenceLayer
assert RealNarrativeCoherenceLayer is extracted.RealNarrativeCoherenceLayer
assert 'core.constitutional_brain' not in sys.modules
"""
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT)
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_dataclass_field_order_remains_public(self):
        fields = importlib.import_module("dataclasses").fields
        self.assertEqual(
            [field.name for field in fields(legacy.SelfDefiningMemory)],
            [
                "memory_id",
                "event_description",
                "personal_meaning",
                "identity_relevance",
                "emotional_intensity",
                "life_period",
                "themes",
                "timestamp",
            ],
        )
        self.assertEqual(
            [field.name for field in fields(legacy.LifeChapter)],
            [
                "chapter_id",
                "title",
                "time_period",
                "key_memories",
                "central_theme",
                "emotional_tone",
                "identity_impact",
            ],
        )

    def test_public_method_signatures_remain_compatible(self):
        cls = legacy.RealNarrativeCoherenceLayer
        expected = {
            "__init__": ("self", "memory_system", "emotional_weighting", "consciousness"),
            "identify_self_defining_memory": ("self", "memory_id", "event_description", "context"),
            "construct_life_chapter": ("self", "title", "start_time", "end_time", "memory_ids"),
            "construct_identity_narrative": ("self",),
            "get_life_story_summary": ("self",),
            "get_statistics": ("self",),
        }
        for method_name, parameter_names in expected.items():
            with self.subTest(method=method_name):
                signature = inspect.signature(getattr(cls, method_name))
                self.assertEqual(tuple(signature.parameters), parameter_names)
        init_signature = inspect.signature(cls.__init__)
        for parameter_name in ("memory_system", "emotional_weighting", "consciousness"):
            self.assertIsNone(init_signature.parameters[parameter_name].default)

    def test_constructor_keeps_collaborator_identity_empty_state_and_banner(self):
        memory = object()
        emotional = SimpleNamespace(emotional_weights={})
        consciousness = object()
        layer, output = make_layer(memory, emotional, consciousness)

        self.assertIs(layer.memory, memory)
        self.assertIs(layer.emotional_weighting, emotional)
        self.assertIs(layer.consciousness, consciousness)
        self.assertEqual(layer.self_defining_memories, {})
        self.assertEqual(layer.life_chapters, [])
        self.assertEqual(layer.narrative_themes, {})
        self.assertEqual(layer.identity_narrative, [])
        self.assertEqual(layer.total_self_defining_memories, 0)
        self.assertEqual(layer.narrative_coherence_score, 0.0)
        self.assertEqual(layer.temporal_coherence, 0.0)
        self.assertEqual(layer.thematic_coherence, 0.0)
        self.assertEqual(
            output,
            "📖🧬 POST 57 - RealNarrativeCoherenceLayer initialized "
            "(Life story construction active)\n",
        )

    def test_relevance_threshold_is_inclusive_at_point_six(self):
        layer, _ = make_layer()
        with patch.object(layer, "_assess_identity_relevance", side_effect=[0.599, 0.6]):
            self.assertIsNone(layer.identify_self_defining_memory(1, "below", {}))
            accepted = layer.identify_self_defining_memory(2, "at threshold", {})

        self.assertIsNone(layer.self_defining_memories.get(1))
        self.assertEqual(accepted.identity_relevance, 0.6)
        self.assertEqual(layer.total_self_defining_memories, 1)

    def test_relevance_formula_defaults_keywords_context_and_cap(self):
        layer, _ = make_layer()
        self.assertEqual(layer._assess_identity_relevance("ordinary event", {}), 0.5)
        self.assertEqual(
            layer._assess_identity_relevance("ordinary event", {"identity_relevant": True}),
            0.8,
        )
        self.assertEqual(layer._assess_identity_relevance("I became a parent", {}), 0.6)
        self.assertEqual(
            layer._assess_identity_relevance(
                "I became realized learned changed grew understand who I am my life important to me",
                {},
            ),
            1.0,
        )

    def test_identification_updates_memory_themes_counters_timestamp_and_replacement(self):
        layer, _ = make_layer()
        with patch("time.time", return_value=123.5):
            first = layer.identify_self_defining_memory(
                7,
                "I became a friend and achieved success",
                {"personal_meaning": "A meaningful beginning", "life_period": "adolescence"},
            )
        self.assertEqual(first.identity_relevance, 0.6)
        self.assertEqual(first.emotional_intensity, 0.5)
        self.assertEqual(first.personal_meaning, "A meaningful beginning")
        self.assertEqual(first.life_period, "adolescence")
        self.assertEqual(first.themes, ["agency", "communion"])
        self.assertEqual(first.timestamp, 123.5)

        with patch("time.time", return_value=456.0):
            second = layer.identify_self_defining_memory(
                7,
                "I learned from a lost opportunity and changed",
                {"identity_relevant": True},
            )

        self.assertIs(layer.self_defining_memories[7], second)
        self.assertEqual(second.themes, ["redemption", "contamination"])
        self.assertEqual(layer.total_self_defining_memories, 2)
        self.assertEqual(
            layer.narrative_themes,
            {"agency": 1, "communion": 1, "redemption": 1, "contamination": 1},
        )
        self.assertEqual(second.timestamp, 456.0)

    def test_rejected_memory_has_no_state_side_effects(self):
        layer, _ = make_layer()
        self.assertIsNone(layer.identify_self_defining_memory(3, "ordinary event", {}))
        self.assertEqual(layer.self_defining_memories, {})
        self.assertEqual(layer.narrative_themes, {})
        self.assertEqual(layer.total_self_defining_memories, 0)

    def test_emotional_weight_is_used_when_present_and_defaults_when_absent(self):
        weight = SimpleNamespace(emotional_intensity=0.91, valence=0.42)
        emotional = SimpleNamespace(emotional_weights={4: weight})
        layer, _ = make_layer(emotional_weighting=emotional)
        memory = layer.identify_self_defining_memory(4, "I became confident", {})
        self.assertEqual(memory.emotional_intensity, 0.91)

        no_weight = layer.identify_self_defining_memory(5, "I became independent", {})
        self.assertEqual(no_weight.emotional_intensity, 0.5)

    def test_chapter_construction_uses_memory_themes_tone_impact_and_retains_list_alias(self):
        weights = {
            1: SimpleNamespace(emotional_intensity=0.7, valence=0.4),
            2: SimpleNamespace(emotional_intensity=0.8, valence=-0.2),
        }
        layer, _ = make_layer(emotional_weighting=SimpleNamespace(emotional_weights=weights))
        layer.identify_self_defining_memory(1, "I achieved success with friends", {"identity_relevant": True})
        layer.identify_self_defining_memory(2, "I overcame a challenge", {"identity_relevant": True})
        memory_ids = [1, 2]
        chapter_uuid = UUID("12345678-1234-5678-1234-567812345678")
        with patch(f"{EXTRACTED_MODULE}.uuid.uuid4", return_value=chapter_uuid):
            chapter = layer.construct_life_chapter("Turning point", 10.0, 20.0, memory_ids)

        self.assertEqual(chapter.chapter_id, str(chapter_uuid))
        self.assertEqual(chapter.title, "Turning point")
        self.assertEqual(chapter.time_period, (10.0, 20.0))
        self.assertEqual(chapter.central_theme, "agency")
        self.assertEqual(chapter.emotional_tone, "mixed")
        self.assertEqual(chapter.identity_impact, 0.8)
        self.assertIs(chapter.key_memories, memory_ids)
        self.assertIs(layer.life_chapters[-1], chapter)
        memory_ids.append(99)
        self.assertEqual(chapter.key_memories, [1, 2, 99])

    def test_empty_chapter_has_exploration_neutral_and_default_impact(self):
        layer, _ = make_layer()
        ids = []
        chapter = layer.construct_life_chapter("Undocumented period", 0.0, 1.0, ids)
        self.assertEqual(chapter.central_theme, "exploration")
        self.assertEqual(chapter.emotional_tone, "neutral")
        self.assertEqual(chapter.identity_impact, 0.5)
        self.assertIs(chapter.key_memories, ids)

    def test_emotional_tone_uses_strict_positive_and_negative_boundaries(self):
        emotional = SimpleNamespace(
            emotional_weights={
                1: SimpleNamespace(valence=0.3),
                2: SimpleNamespace(valence=-0.3),
                3: SimpleNamespace(valence=0.31),
                4: SimpleNamespace(valence=-0.31),
            }
        )
        layer, _ = make_layer(emotional_weighting=emotional)
        self.assertEqual(layer._assess_chapter_emotional_tone([1]), "mixed")
        self.assertEqual(layer._assess_chapter_emotional_tone([2]), "mixed")
        self.assertEqual(layer._assess_chapter_emotional_tone([3]), "positive")
        self.assertEqual(layer._assess_chapter_emotional_tone([4]), "negative")
        self.assertEqual(layer._assess_chapter_emotional_tone([99]), "neutral")

    def test_identity_narrative_sorts_temporally_and_preserves_impact_boundary(self):
        layer, _ = make_layer()
        later = legacy.LifeChapter("later", "Later", (20.0, 30.0), [], "agency", "positive", 0.70001)
        early = legacy.LifeChapter("early", "Early", (10.0, 15.0), [], "communion", "mixed", 0.7)
        last = legacy.LifeChapter("last", "Last", (40.0, 50.0), [], "agency", "neutral", 0.2)
        layer.life_chapters[:] = [later, early, last]

        narrative = layer.construct_identity_narrative()

        self.assertEqual(
            [segment.split(":", 1)[0] for segment in narrative],
            ["Early", "Later", "Last"],
        )
        self.assertEqual(
            narrative,
            [
                "Early: A chapter focused on communion, characterized by mixed emotions. "
                "This period moderately shaped identity.",
                "Later: A chapter focused on agency, characterized by positive emotions. "
                "This period significantly shaped identity.",
                "Last: A chapter focused on agency, characterized by neutral emotions. "
                "This period moderately shaped identity.",
            ],
        )
        self.assertEqual(layer.identity_narrative, narrative)
        self.assertEqual(layer.temporal_coherence, 1.0)
        self.assertAlmostEqual(layer.thematic_coherence, 5.0 / 6.0)
        self.assertAlmostEqual(layer.narrative_coherence_score, 11.0 / 12.0)
        self.assertEqual(layer.life_chapters, [later, early, last])

    def test_insufficient_chapters_set_score_half_but_leave_component_scores_unchanged(self):
        layer, _ = make_layer()
        layer.temporal_coherence = 0.25
        layer.thematic_coherence = 0.75
        layer.life_chapters.append(
            legacy.LifeChapter("only", "Only", (1.0, 2.0), [], "agency", "neutral", 0.5)
        )

        self.assertEqual(layer.construct_identity_narrative()[0].split(":", 1)[0], "Only")
        self.assertEqual(layer.narrative_coherence_score, 0.5)
        self.assertEqual(layer.temporal_coherence, 0.25)
        self.assertEqual(layer.thematic_coherence, 0.75)

    def test_two_chapter_coherence_and_getters_report_live_state(self):
        layer, _ = make_layer()
        layer.life_chapters.extend(
            [
                legacy.LifeChapter("1", "One", (1.0, 2.0), [], "agency", "neutral", 0.5),
                legacy.LifeChapter("2", "Two", (2.0, 3.0), [], "communion", "neutral", 0.5),
            ]
        )
        layer.narrative_themes.update({"agency": 3, "communion": 2, "redemption": 1, "neutral": 0})
        layer.total_self_defining_memories = 6
        narrative = layer.construct_identity_narrative()
        self.assertEqual(len(narrative), 2)
        self.assertEqual(layer.temporal_coherence, 1.0)
        self.assertEqual(layer.thematic_coherence, 0.5)
        self.assertEqual(layer.narrative_coherence_score, 0.75)

        summary = layer.get_life_story_summary()
        stats = layer.get_statistics()
        self.assertEqual(summary["total_chapters"], 2)
        self.assertEqual(summary["self_defining_memories"], 6)
        self.assertEqual(summary["dominant_themes"], [("agency", 3), ("communion", 2), ("redemption", 1)])
        self.assertEqual(summary["identity_narrative_segments"], 2)
        self.assertEqual(summary["narrative_coherence"], 0.75)
        self.assertEqual(stats["total_self_defining_memories"], 6)
        self.assertEqual(stats["life_chapters"], 2)
        self.assertEqual(stats["narrative_themes"], 4)
        self.assertEqual(stats["narrative_coherence_score"], 0.75)
        self.assertEqual(stats["temporal_coherence"], 1.0)
        self.assertEqual(stats["thematic_coherence"], 0.5)
        summary["dominant_themes"].clear()
        self.assertTrue(layer.narrative_themes)

    def test_consumers_read_extracted_memory_map_and_coherence_score(self):
        narrative, _ = make_layer()
        narrative.identify_self_defining_memory(
            10,
            "I achieved a goal",
            {"identity_relevant": True},
        )

        with redirect_stdout(StringIO()):
            transitions = legacy.RealReminiscenceBumpClustering(narrative_coherence=narrative)
        transition = transitions.detect_identity_transition([10, 11, 12], (0.0, 10.0))
        self.assertIsNotNone(transition)
        self.assertEqual(transition.transition_type, "consolidation")
        self.assertEqual(transition.identity_shift, "development_of_autonomy")
        self.assertEqual(transition.impact_score, 0.5)
        self.assertIsNone(transitions.detect_identity_transition([10, 11, 12, 13], (0.0, 10.0)))

        narrative.narrative_coherence_score = 0.8
        with redirect_stdout(StringIO()):
            bootstrap = legacy.RealSelfMemoryBootstrapLoop(narrative_coherence=narrative)
        self.assertAlmostEqual(bootstrap._compute_coherence(SimpleNamespace(traits={})), 0.74)


if __name__ == "__main__":
    unittest.main()
