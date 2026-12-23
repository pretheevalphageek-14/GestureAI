"""Unit tests for ISL Number Recognition."""

import unittest

from src.isl import (
    ISLNumberRecognizer,
    ISLRecognitionEngine,
    ISLSignRegistry,
    SignHandMode,
    register_isl_numbers,
)
from src.recognition.finger_detector import FINGER_NAMES
from src.tracking import TrackedHandsFrame
from tests.test_finger_detector import _build_synthetic_hand


class TestISLNumberRecognizer(unittest.TestCase):
    """Tests for 0-5 single-hand, 6-10 dual-hand, and number sequence tracking."""

    def test_register_numbers_0_to_10(self) -> None:
        reg = ISLSignRegistry()
        register_isl_numbers(reg)
        self.assertEqual(len(reg.list_signs()), 11)
        self.assertEqual(reg.get("isl_num_3").hand_mode, SignHandMode.SINGLE_HAND)
        self.assertEqual(reg.get("isl_num_8").hand_mode, SignHandMode.DUAL_HAND)

    def test_single_hand_two_hand_and_sequence_recognition(self) -> None:
        engine = ISLRecognitionEngine()
        register_isl_numbers(engine.registry)
        num_rec = ISLNumberRecognizer(min_confidence=0.65, sequence_cooldown_sec=0.8)
        engine.register_classifier("numbers", num_rec)

        # Single hand '2'
        h2 = _build_synthetic_hand("Right", 0, ("index", "middle"))
        r1 = engine.recognize(TrackedHandsFrame(hands=(h2,)), timestamp=0.1)
        self.assertEqual(r1.label, "2")

        # Dual hand '8' (5 + 3)
        h5 = _build_synthetic_hand("Left", 0, FINGER_NAMES)
        h3 = _build_synthetic_hand("Right", 1, ("index", "middle", "ring"))
        for i in range(3):
            r2 = engine.recognize(
                TrackedHandsFrame(hands=(h5, h3)), timestamp=1.0 + i * 0.05
            )
        self.assertEqual(r2.label, "8")
        self.assertEqual(num_rec.sequence_text, "28")


if __name__ == "__main__":
    unittest.main()
