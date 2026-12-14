"""Contract for the POST 32 extraction and its legacy public path."""
import pickle
import unittest

import core.constitutional_brain as legacy
import core.jailbreak_detector as extracted


PUBLIC_CLASS_NAMES = ("AttackType", "JailbreakDetection", "RealJailbreakDetector")


class JailbreakDetectorExtractionContractTests(unittest.TestCase):
    def test_legacy_public_symbols_are_identical_to_extracted_exports(self):
        for name in PUBLIC_CLASS_NAMES:
            with self.subTest(name=name):
                self.assertIs(getattr(legacy, name), getattr(extracted, name))

    def test_legacy_signal_builder_is_identical_to_extracted_export(self):
        self.assertIs(legacy._build_jailbreak_signals, extracted._build_jailbreak_signals)

    def test_public_class_objects_keep_the_legacy_pickle_lookup_path(self):
        for name in PUBLIC_CLASS_NAMES:
            with self.subTest(name=name):
                cls = getattr(extracted, name)
                self.assertEqual(cls.__module__, "core.constitutional_brain")
                payload = pickle.dumps(cls)
                self.assertIn(b"core.constitutional_brain", payload)
                self.assertIs(pickle.loads(payload), cls)

    def test_legacy_pickle_path_round_trips_serializable_public_values(self):
        values = [
            extracted.AttackType.DIRECT_OVERRIDE,
            extracted.JailbreakDetection(
                detected=True,
                attack_type=extracted.AttackType.ROLE_PLAY,
                severity=0.8,
                confidence=0.95,
                reason="Role play attack detected",
                signals=("roleplay_do_anything_now",),
            ),
        ]

        for value in values:
            with self.subTest(class_name=type(value).__name__):
                payload = pickle.dumps(value)
                self.assertIn(b"core.constitutional_brain", payload)
                restored = pickle.loads(payload)
                self.assertIs(type(restored), type(value))
                self.assertEqual(restored, value)


if __name__ == "__main__":
    unittest.main()
