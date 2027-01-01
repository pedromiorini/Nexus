"""Contrato: entradas inválidas de focus_on são recusadas atomicamente."""

import unittest

from core.cognitivo.attention import AttentionalSpotlight, StimulusItem


def _stimulus(stimulus_id, salience=0.5):
    return StimulusItem(
        stimulus_id=stimulus_id,
        stimulus_type="visual",
        content=stimulus_id,
        salience=salience,
        priority=0.0,
        timestamp=0.0,
    )


class AttentionalSpotlightStimulusIdentityContractTests(unittest.TestCase):
    def test_non_stimulus_items_raise_type_error_without_mutating_state(self):
        for invalid in (None, object(), {"stimulus_id": "invalid"}):
            with self.subTest(invalid_type=type(invalid).__name__):
                spotlight = AttentionalSpotlight(capacity=1)
                retained = _stimulus("retained", salience=0.9)
                spotlight.focus_on(retained, strength=0.4)

                original_items = tuple(spotlight.spotlight)
                original_focus = spotlight.current_focus
                original_history = tuple(spotlight.focus_history)

                with self.assertRaises(TypeError):
                    spotlight.focus_on(invalid, strength=0.8)

                self.assertEqual(tuple(spotlight.spotlight), original_items)
                self.assertIs(spotlight.spotlight[0], retained)
                self.assertIs(spotlight.current_focus, original_focus)
                self.assertEqual(tuple(spotlight.focus_history), original_history)


if __name__ == "__main__":
    unittest.main()
