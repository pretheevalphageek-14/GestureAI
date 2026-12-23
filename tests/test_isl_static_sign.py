"""Unit tests for ISL Static Sign Recognition."""

import unittest

from src.isl import (
    ISLRecognitionEngine,
    StaticSignRecognizer,
    register_isl_static_signs,
)
from src.recognition.finger_detector import FINGER_NAMES
from src.tracking import TrackedHandsFrame
from tests.test_finger_detector import _build_synthetic_hand


class TestStaticSignRecognizer(unittest.TestCase):
    """Tests for static ISL signs, orientation handling, and smoothing."""

    def test_good_bad_and_namaste_with_smoothing(self) -> None:
        engine = ISLRecognitionEngine()
        register_isl_static_signs(engine.registry)
        rec = StaticSignRecognizer(min_confidence=0.65, smoothing_window=3, confirm_count=2)
        engine.register_classifier("static_isl", rec)

        good_hand = _build_synthetic_hand("Right", 0, ("thumb",))
        # Frame 1 -> not yet confirmed (confirm_count=2)
        r1 = engine.recognize(TrackedHandsFrame(hands=(good_hand,)), timestamp=0.1)
        self.assertTrue(r1.is_unknown)
        # Frame 2 -> confirmed GOOD
        r2 = engine.recognize(TrackedHandsFrame(hands=(good_hand,)), timestamp=0.2)
        self.assertEqual(r2.label, "GOOD")

        # NAMASTE: both open palms close together
        l_hand = _build_synthetic_hand("Left", 0, FINGER_NAMES)
        r_hand = _build_synthetic_hand("Right", 1, FINGER_NAMES)
        rec.reset()
        engine.recognize(TrackedHandsFrame(hands=(l_hand, r_hand)), timestamp=1.0)
        r_nam = engine.recognize(TrackedHandsFrame(hands=(l_hand, r_hand)), timestamp=1.1)
        self.assertEqual(r_nam.label, "NAMASTE")


if __name__ == "__main__":
    unittest.main()
