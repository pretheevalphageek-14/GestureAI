"""Unit tests for the Static Gesture Recognition module."""

import unittest
from typing import Iterable

from src.recognition import (
    FINGER_NAMES,
    CustomGestureRule,
    FingerState,
    HandFingerStates,
    HandOrientation,
    PalmFacing,
    StaticGestureRecognizer,
)
from tests.test_finger_detector import _build_synthetic_hand


def _states(
    hand: str,
    extended: Iterable[str],
    conf: float = 0.9,
) -> HandFingerStates:
    ext = set(extended)
    return HandFingerStates(
        hand=hand,
        hand_index=0,
        fingers={
            n: (FingerState.EXTENDED if n in ext else FingerState.FOLDED)
            for n in FINGER_NAMES
        },
        confidences={n: conf for n in FINGER_NAMES},
    )


def _with_pinch_tips(hand, tip_distance: float = 0.02):
    """Move thumb_tip (4) close to index_tip (8) to simulate OK or Pinch."""
    pts = list(hand.landmarks)
    idx_tip = pts[8]
    pts[4] = type(idx_tip)(
        4,
        idx_tip.x - tip_distance,
        idx_tip.y,
        idx_tip.z,
        idx_tip.pixel_x,
        idx_tip.pixel_y,
    )
    return type(hand)(hand.hand_index, hand.handedness, hand.confidence, tuple(pts))


class TestStaticGestureRecognizer(unittest.TestCase):
    """Tests for all 13 built-in static gestures, custom rules, and unknown."""

    def setUp(self) -> None:
        self.recognizer = StaticGestureRecognizer()

    def test_standard_finger_combination_gestures(self) -> None:
        cases = [
            ("open_palm", FINGER_NAMES),
            ("closed_fist", ()),
            ("peace_sign", ("index", "middle")),
            ("pointing", ("index",)),
            ("rock_sign", ("index", "pinky")),
            ("three_fingers", ("index", "middle", "ring")),
            ("four_fingers", ("index", "middle", "ring", "pinky")),
            ("call_me", ("thumb", "pinky")),
        ]
        for expected_name, ext in cases:
            hand = _build_synthetic_hand("Left", extended_fingers=ext)
            res = self.recognizer.recognize_hand(hand, _states("Left", ext))
            self.assertEqual(res.gesture, expected_name)
            self.assertTrue(res.detected)
            self.assertGreater(res.confidence, 0.7)
            self.assertLess(res.confidence, 0.99)

    def test_thumbs_up_and_thumbs_down(self) -> None:
        up_hand = _build_synthetic_hand("Right", extended_fingers=("thumb",))
        res_up = self.recognizer.recognize_hand(up_hand, _states("Right", ("thumb",)))
        self.assertEqual(res_up.gesture, "thumbs_up")

        down_hand = _build_synthetic_hand(
            "Right", extended_fingers=("thumb",), rotation_deg=180.0
        )
        res_down = self.recognizer.recognize_hand(
            down_hand, _states("Right", ("thumb",))
        )
        self.assertEqual(res_down.gesture, "thumbs_down")

    def test_ok_sign_and_pinch_disambiguation(self) -> None:
        ok_hand = _with_pinch_tips(
            _build_synthetic_hand("Left", extended_fingers=("middle", "ring", "pinky"))
        )
        ok_res = self.recognizer.recognize_hand(
            ok_hand, _states("Left", ("middle", "ring", "pinky"))
        )
        self.assertEqual(ok_res.gesture, "ok_sign")

        pinch_hand = _with_pinch_tips(
            _build_synthetic_hand("Left", partial_fingers=("thumb", "index"))
        )
        pinch_states = _states("Left", ())
        pinch_states.fingers["thumb"] = FingerState.PARTIALLY_EXTENDED
        pinch_states.fingers["index"] = FingerState.PARTIALLY_EXTENDED
        pinch_res = self.recognizer.recognize_hand(pinch_hand, pinch_states)
        self.assertEqual(pinch_res.gesture, "pinch")

    def test_stop_gesture_vs_open_palm(self) -> None:
        hand = _build_synthetic_hand("Left", extended_fingers=FINGER_NAMES)
        # Squeeze index_tip and pinky_tip closer to simulate fingers together
        pts = list(hand.landmarks)
        pts[8] = type(pts[8])(8, 0.48, pts[8].y, 0.0, 614, pts[8].pixel_y)
        pts[20] = type(pts[20])(20, 0.54, pts[20].y, 0.0, 691, pts[20].pixel_y)
        stop_hand = type(hand)(0, "Left", 0.95, tuple(pts))

        upright_facing = HandOrientation(
            hand="Left",
            palm_facing=PalmFacing.FACING_CAMERA,
            palm_normal=(0.0, 0.0, -1.0),
            rotation_deg=5.0,
            inclination_deg=5.0,
            finger_direction="up",
            palm_center=(0.5, 0.6, 0.0),
            hand_center=(0.5, 0.55, 0.0),
            bounding_box=(0.4, 0.3, 0.6, 0.75),
            palm_scale=0.21,
        )
        res = self.recognizer.recognize_hand(
            stop_hand, _states("Left", FINGER_NAMES), orientation=upright_facing
        )
        self.assertEqual(res.gesture, "stop_gesture")

    def test_unknown_and_custom_gesture_hook(self) -> None:
        hand = _build_synthetic_hand("Left", extended_fingers=("middle",))
        res = self.recognizer.recognize_hand(hand, _states("Left", ("middle",)))
        self.assertEqual(res.gesture, "unknown")
        self.assertFalse(res.detected)

        self.recognizer.register_custom_gesture(
            CustomGestureRule(
                name="custom_middle_only",
                matcher=lambda h, fs, o: 0.85
                if fs.fingers["middle"] == FingerState.EXTENDED
                and fs.fingers["index"] == FingerState.FOLDED
                else None,
            )
        )
        custom_res = self.recognizer.recognize_hand(hand, _states("Left", ("middle",)))
        self.assertEqual(custom_res.gesture, "custom_middle_only")
        self.assertTrue(custom_res.detected)


if __name__ == "__main__":
    unittest.main()
