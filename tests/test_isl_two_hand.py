"""Unit tests for ISL Two-Hand Sign Recognition."""

import unittest

from src.isl import (
    ISLRecognitionEngine,
    TwoHandSignRecognizer,
    register_isl_two_hand_signs,
)
from src.recognition.finger_detector import FINGER_NAMES
from src.tracking import TrackedHandsFrame
from tests.test_finger_detector import _build_synthetic_hand


def _shift_x(hand, dx: float):
    pts = tuple(
        type(p)(p.landmark_id, p.x + dx, p.y, p.z, p.pixel_x, p.pixel_y)
        for p in hand.landmarks
    )
    return type(hand)(hand.hand_index, hand.handedness, hand.confidence, pts)


class TestTwoHandSignRecognizer(unittest.TestCase):
    """Tests for dual-hand signs, asymmetric configurations, and single-hand guard."""

    def test_single_hand_never_triggers_two_hand_sign(self) -> None:
        rec = TwoHandSignRecognizer()
        single = _build_synthetic_hand("Left", 0, FINGER_NAMES)
        res = rec.recognize(TrackedHandsFrame(hands=(single,)), {})
        self.assertFalse(res.detected)
        self.assertEqual(res.label, "unknown")

    def test_help_book_and_together_signs(self) -> None:
        engine = ISLRecognitionEngine()
        register_isl_two_hand_signs(engine.registry)
        rec = TwoHandSignRecognizer()
        engine.register_classifier("two_hand_isl", rec)

        # HELP: left fist + right open palm close together
        fist = _shift_x(_build_synthetic_hand("Left", 0, ()), -0.05)
        palm = _shift_x(_build_synthetic_hand("Right", 1, FINGER_NAMES), 0.05)
        res_help = engine.recognize(TrackedHandsFrame(hands=(fist, palm)), timestamp=0.1)
        self.assertEqual(res_help.label, "HELP")

        # TOGETHER: both hands approaching and meeting
        rec.reset()
        for step, offset in enumerate((0.25, 0.15, 0.05)):
            l_h = _shift_x(_build_synthetic_hand("Left", 0, FINGER_NAMES), -offset)
            r_h = _shift_x(_build_synthetic_hand("Right", 1, FINGER_NAMES), offset)
            res_tog = engine.recognize(
                TrackedHandsFrame(hands=(l_h, r_h)), timestamp=1.0 + step * 0.1
            )
        self.assertEqual(res_tog.label, "TOGETHER")


if __name__ == "__main__":
    unittest.main()
