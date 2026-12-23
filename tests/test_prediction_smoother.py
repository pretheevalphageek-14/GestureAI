"""Unit tests for the Prediction Smoothing and Stability Engine."""

import unittest
from typing import Optional

from config.settings import SmoothingConfig
from src.recognition import (
    CombinedGestureResult,
    HandGestureSummary,
    PredictionSmoother,
    UnifiedGestureOutput,
)


def _hand_summary(
    hand: str,
    gesture: str,
    gesture_type: str = "static",
    conf: float = 0.88,
    count: int = 2,
) -> HandGestureSummary:
    return HandGestureSummary(
        hand=hand,
        finger_count=count,
        gesture=gesture,
        gesture_type=gesture_type,
        confidence=conf,
        finger_states={},
        palm_facing="facing_camera",
        static_gesture=gesture if gesture_type == "static" else "open_palm",
        dynamic_gesture=gesture if gesture_type == "dynamic" else "none",
    )


def _unified(
    ts: float,
    left: Optional[HandGestureSummary] = None,
    right: Optional[HandGestureSummary] = None,
    comb_name: str = "none",
    comb_conf: float = 0.0,
) -> UnifiedGestureOutput:
    return UnifiedGestureOutput(
        timestamp=ts,
        hands_detected=int(left is not None) + int(right is not None),
        combined_finger_count=(left.finger_count if left else 0)
        + (right.finger_count if right else 0),
        left_hand=left,
        right_hand=right,
        combined_gesture=CombinedGestureResult(
            left_gesture=left.gesture if left else None,
            right_gesture=right.gesture if right else None,
            name=comb_name,
            active_relations=(comb_name,) if comb_name != "none" else (),
            relative_position="natural_side_by_side" if (left and right) else None,
            inter_hand_distance=0.4 if (left and right) else None,
            detected=comb_name != "none",
            confidence=comb_conf,
        ),
        processing_time_ms=0.2,
    )


class TestPredictionSmoother(unittest.TestCase):
    """Tests for temporal voting, false-positive suppression, events, and cooldown."""

    def test_single_frame_false_positive_suppressed_and_confirmed_on_vote(self) -> None:
        smoother = PredictionSmoother(
            SmoothingConfig(static_window_size=5, static_confirm_count=3)
        )
        # Single-frame glitch does not confirm peace_sign
        s1 = smoother.smooth(_unified(0.0, left=_hand_summary("Left", "peace_sign")))
        self.assertEqual(s1.left_gesture, "unknown")
        self.assertEqual(s1.events, ())

        # Two more frames confirm peace_sign and emit exactly one 'started' event
        smoother.smooth(_unified(0.05, left=_hand_summary("Left", "peace_sign")))
        s3 = smoother.smooth(_unified(0.10, left=_hand_summary("Left", "peace_sign")))
        self.assertEqual(s3.left_gesture, "peace_sign")
        self.assertEqual(len(s3.events), 1)
        self.assertEqual(s3.events[0].event_type, "started")
        self.assertEqual(s3.events[0].gesture, "peace_sign")

        # Held gesture does not re-emit 'started'
        s4 = smoother.smooth(_unified(0.15, left=_hand_summary("Left", "peace_sign")))
        self.assertEqual(s4.events, ())

    def test_missing_hand_emits_ended_event_and_clears_state(self) -> None:
        smoother = PredictionSmoother(
            SmoothingConfig(static_window_size=3, static_confirm_count=2)
        )
        smoother.smooth(_unified(0.0, right=_hand_summary("Right", "open_palm")))
        s2 = smoother.smooth(_unified(0.05, right=_hand_summary("Right", "open_palm")))
        self.assertEqual(s2.right_gesture, "open_palm")

        # Hand disappears
        s3 = smoother.smooth(_unified(0.10, right=None))
        self.assertIsNone(s3.right_gesture)
        self.assertEqual(len(s3.events), 1)
        self.assertEqual(s3.events[0].event_type, "ended")
        self.assertEqual(s3.events[0].target, "Right")

    def test_dynamic_gesture_passes_through_without_excessive_lag(self) -> None:
        smoother = PredictionSmoother()
        s = smoother.smooth(
            _unified(
                0.5,
                left=_hand_summary(
                    "Left", "swipe_left", gesture_type="dynamic", conf=0.88
                ),
            )
        )
        self.assertEqual(s.left_gesture, "swipe_left")
        self.assertEqual(s.events[0].event_type, "started")

    def test_combined_gesture_stabilization(self) -> None:
        smoother = PredictionSmoother(
            SmoothingConfig(combined_window_size=4, combined_confirm_count=2)
        )
        left = _hand_summary("Left", "open_palm")
        right = _hand_summary("Right", "open_palm")

        s1 = smoother.smooth(_unified(0.0, left, right, "both_hands_open", 0.9))
        self.assertEqual(s1.combined_gesture, "none")

        s2 = smoother.smooth(_unified(0.05, left, right, "both_hands_open", 0.9))
        self.assertEqual(s2.combined_gesture, "both_hands_open")
        self.assertTrue(
            any(e.target == "Combined" and e.event_type == "started" for e in s2.events)
        )

    def test_config_validation_rejects_wrong_type_and_non_positive_windows(self) -> None:
        from config.settings import AppConfig

        with self.assertRaises(TypeError):
            PredictionSmoother(AppConfig())  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            PredictionSmoother(SmoothingConfig(static_window_size=0))

        with self.assertRaises(ValueError):
            PredictionSmoother(SmoothingConfig(combined_confirm_count=0))


if __name__ == "__main__":
    unittest.main()
