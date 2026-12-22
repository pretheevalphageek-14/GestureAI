"""Unit tests for Two-Hand Combined Gesture Recognition."""

import unittest
from typing import Optional

from src.recognition import (
    DualHandSpatialAnalysis,
    DynamicGestureResult,
    FingerState,
    HandOrientation,
    PalmFacing,
    StaticGestureResult,
    TwoHandGestureRecognizer,
)


def _static(hand: str, gesture: str, conf: float = 0.9) -> StaticGestureResult:
    return StaticGestureResult(
        gesture=gesture,
        hand=hand,
        confidence=conf,
        detected=gesture != "unknown",
        finger_states={"thumb": FingerState.EXTENDED},
    )


def _orient(hand: str, cx: float) -> HandOrientation:
    return HandOrientation(
        hand=hand,
        palm_facing=PalmFacing.FACING_CAMERA,
        palm_normal=(0.0, 0.0, -1.0),
        rotation_deg=0.0,
        inclination_deg=0.0,
        finger_direction="up",
        palm_center=(cx, 0.5, 0.0),
        hand_center=(cx, 0.5, 0.0),
        bounding_box=(cx - 0.1, 0.3, cx + 0.1, 0.7),
        palm_scale=0.2,
    )


def _spatial(
    dist: Optional[float] = 0.4,
    rel: str = "natural_side_by_side",
    has_left: bool = True,
    has_right: bool = True,
) -> DualHandSpatialAnalysis:
    return DualHandSpatialAnalysis(
        left_hand=_orient("Left", 0.3) if has_left else None,
        right_hand=_orient("Right", 0.7) if has_right else None,
        inter_hand_distance=dist,
        relative_position=rel if (has_left and has_right) else None,
    )


def _dyn(hand: str, vx: float, vy: float) -> DynamicGestureResult:
    return DynamicGestureResult(
        hand=hand,
        gesture="none",
        detected=False,
        completed=False,
        confidence=0.0,
        duration_sec=0.0,
        velocity=(vx, vy, 0.0),
        acceleration=(0.0, 0.0),
        direction="stationary",
    )


class TestTwoHandGestureRecognizer(unittest.TestCase):
    """Tests for matching, different, distance, relative-motion, and single-hand safety."""

    def test_single_hand_never_invents_combined_gesture(self) -> None:
        rec = TwoHandGestureRecognizer()
        res = rec.recognize(
            _static("Left", "open_palm"),
            None,
            _spatial(dist=None, has_left=True, has_right=False),
        )
        self.assertFalse(res.detected)
        self.assertEqual(res.name, "none")

    def test_matching_and_different_static_combinations(self) -> None:
        rec = TwoHandGestureRecognizer()
        sp = _spatial(dist=0.35)

        self.assertEqual(
            rec.recognize(_static("Left", "open_palm"), _static("Right", "open_palm"), sp).name,
            "both_hands_open",
        )
        self.assertEqual(
            rec.recognize(_static("Left", "closed_fist"), _static("Right", "closed_fist"), sp).name,
            "both_hands_closed",
        )
        self.assertEqual(
            rec.recognize(_static("Left", "peace_sign"), _static("Right", "peace_sign"), sp).name,
            "both_peace_signs",
        )
        self.assertEqual(
            rec.recognize(_static("Left", "open_palm"), _static("Right", "closed_fist"), sp).name,
            "left_open_right_closed",
        )
        self.assertEqual(
            rec.recognize(_static("Left", "pointing"), _static("Right", "open_palm"), sp).name,
            "left_pointing_right_open",
        )

    def test_hands_approaching_meeting_and_separating(self) -> None:
        rec = TwoHandGestureRecognizer()
        for d in (0.50, 0.40, 0.30, 0.16):
            res = rec.recognize(
                _static("Left", "open_palm", 0.7),
                _static("Right", "open_palm", 0.7),
                _spatial(dist=d),
            )
        self.assertIn("hands_approaching", res.active_relations)
        self.assertIn("hands_meeting", res.active_relations)
        self.assertIn("hands_close_together", res.active_relations)

        # Now separate
        seen_relations = set()
        for d in (0.25, 0.35, 0.60):
            res_sep = rec.recognize(
                _static("Left", "open_palm", 0.7),
                _static("Right", "open_palm", 0.7),
                _spatial(dist=d),
            )
            seen_relations.update(res_sep.active_relations)
        self.assertIn("hands_moving_apart", seen_relations)
        self.assertIn("hands_separating", seen_relations)
        self.assertIn("hands_far_apart", seen_relations)

    def test_relative_motion_same_opposite_symmetrical_and_crossing(self) -> None:
        rec = TwoHandGestureRecognizer()
        res_same = rec.recognize(
            _static("Left", "open_palm", 0.7),
            _static("Right", "open_palm", 0.7),
            _spatial(dist=0.35),
            left_dynamic=_dyn("Left", 0.5, 0.0),
            right_dynamic=_dyn("Right", 0.5, 0.0),
        )
        self.assertIn("hands_moving_same_direction", res_same.active_relations)

        res_sym = rec.recognize(
            _static("Left", "open_palm", 0.7),
            _static("Right", "open_palm", 0.7),
            _spatial(dist=0.35, rel="crossed"),
            left_dynamic=_dyn("Left", 0.5, 0.0),
            right_dynamic=_dyn("Right", -0.5, 0.0),
        )
        self.assertIn("symmetrical_movement", res_sym.active_relations)
        self.assertIn("hands_crossing", res_sym.active_relations)


if __name__ == "__main__":
    unittest.main()
