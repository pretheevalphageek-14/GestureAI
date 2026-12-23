"""Unit tests for ISL Alphabet Recognition."""

import unittest

from src.isl import (
    ISLAlphabetRecognizer,
    ISLRecognitionEngine,
    ISLSignRegistry,
    SignHandMode,
    SignMotionType,
    register_isl_alphabet,
)
from src.tracking import TrackedHandsFrame
from tests.test_finger_detector import _build_synthetic_hand


class TestISLAlphabetRecognizer(unittest.TestCase):
    """Tests for ISLRTC A-Z registry, single-hand letters, and duplicate suppression."""

    def test_register_all_26_isl_letters_with_accurate_modes(self) -> None:
        reg = ISLSignRegistry()
        register_isl_alphabet(reg)
        self.assertEqual(len(reg.list_signs()), 26)
        self.assertEqual(reg.get("isl_alpha_a").hand_mode, SignHandMode.DUAL_HAND)
        self.assertEqual(reg.get("isl_alpha_l").hand_mode, SignHandMode.SINGLE_HAND)
        self.assertEqual(reg.get("isl_alpha_j").motion_type, SignMotionType.DYNAMIC)

    def test_single_hand_letters_and_duplicate_suppression(self) -> None:
        engine = ISLRecognitionEngine()
        register_isl_alphabet(engine.registry)
        alpha = ISLAlphabetRecognizer(min_confidence=0.65, duplicate_cooldown_sec=1.0)
        engine.register_classifier("alphabet", alpha)

        # 'L': thumb + index extended
        l_hand = _build_synthetic_hand("Right", 0, ("thumb", "index"))
        res_l = engine.recognize(TrackedHandsFrame(hands=(l_hand,)), timestamp=1.0)
        self.assertTrue(res_l.detected)
        self.assertEqual(res_l.label, "L")

        # Repeated 'L' within cooldown -> suppressed
        res_dup = engine.recognize(TrackedHandsFrame(hands=(l_hand,)), timestamp=1.2)
        self.assertTrue(res_dup.is_unknown)

        # 'I': pinky only (rotated 90 deg to test orientation invariance)
        i_hand = _build_synthetic_hand("Left", 0, ("pinky",), rotation_deg=90.0)
        res_i = engine.recognize(TrackedHandsFrame(hands=(i_hand,)), timestamp=1.5)
        self.assertTrue(res_i.detected)
        self.assertEqual(res_i.label, "I")

        # 'V': index + middle spread apart
        v_hand = _build_synthetic_hand("Right", 0, ("index", "middle"))
        pts = list(v_hand.landmarks)
        pts[8] = type(pts[8])(8, pts[8].x - 0.06, pts[8].y, 0.0, pts[8].pixel_x, pts[8].pixel_y)
        pts[12] = type(pts[12])(12, pts[12].x + 0.06, pts[12].y, 0.0, pts[12].pixel_x, pts[12].pixel_y)
        v_spread = type(v_hand)(0, "Right", 0.95, tuple(pts))
        res_v = engine.recognize(TrackedHandsFrame(hands=(v_spread,)), timestamp=2.0)
        self.assertEqual(res_v.label, "V")


if __name__ == "__main__":
    unittest.main()
