"""Unit and integration tests for Phase 7 Module 1: Advanced Gesture Intelligence."""

import unittest

from src.intelligence import GestureIntelligenceConfig, GestureIntelligenceEngine
from src.recognition.gesture_classifier import HandGestureSummary, UnifiedGestureOutput
from src.recognition.two_hand_gesture import CombinedGestureResult


def _make_hand(
    side: str = "Right",
    gesture: str = "open_palm",
    gesture_type: str = "static",
    confidence: float = 0.85,
    static_gesture: str = "open_palm",
    dynamic_gesture: str = "none",
    palm_facing: str = "camera",
) -> HandGestureSummary:
    return HandGestureSummary(
        hand=side,
        finger_count=5,
        gesture=gesture,
        gesture_type=gesture_type,
        confidence=confidence,
        finger_states={
            "thumb": "extended",
            "index": "extended",
            "middle": "extended",
            "ring": "extended",
            "pinky": "extended",
        },
        palm_facing=palm_facing,
        static_gesture=static_gesture,
        dynamic_gesture=dynamic_gesture,
    )


def _make_output(
    left: HandGestureSummary | None = None,
    right: HandGestureSummary | None = None,
) -> UnifiedGestureOutput:
    count = int(left is not None) + int(right is not None)
    return UnifiedGestureOutput(
        timestamp=1.0,
        hands_detected=count,
        combined_finger_count=(left.finger_count if left else 0)
        + (right.finger_count if right else 0),
        left_hand=left,
        right_hand=right,
        combined_gesture=CombinedGestureResult(
            left_gesture=left.gesture if left else None,
            right_gesture=right.gesture if right else None,
            name="none",
            active_relations=(),
            relative_position=None,
            inter_hand_distance=None,
            detected=False,
            confidence=0.0,
        ),
        processing_time_ms=2.0,
    )


class TestGestureIntelligenceEngine(unittest.TestCase):
    """Tests for calibration, conflict resolution, context prioritization, and unknown rejection."""

    def test_unknown_palm_applies_calibration_penalty(self) -> None:
        engine = GestureIntelligenceEngine()
        hand = _make_hand(confidence=0.80, palm_facing="unknown")
        res = engine.enhance(_make_output(right=hand), active_mode="recognition")
        self.assertIsNotNone(res.output.right_hand)
        assert res.output.right_hand is not None
        self.assertAlmostEqual(res.output.right_hand.confidence, 0.72, places=3)
        self.assertEqual(res.calibration_factors["Right"], 0.9)

    def test_low_confidence_rejected_to_unknown(self) -> None:
        engine = GestureIntelligenceEngine(
            GestureIntelligenceConfig(min_static_confidence=0.60)
        )
        hand = _make_hand(confidence=0.45, palm_facing="camera")
        res = engine.enhance(_make_output(right=hand), active_mode="recognition")
        assert res.output.right_hand is not None
        self.assertEqual(res.output.right_hand.gesture, "unknown")
        self.assertEqual(res.output.right_hand.gesture_type, "none")
        self.assertEqual(res.output.right_hand.confidence, 0.0)

    def test_gesture_os_mode_resolves_static_vs_dynamic_conflict(self) -> None:
        engine = GestureIntelligenceEngine(
            GestureIntelligenceConfig(gesture_os_min_confidence=0.75)
        )
        hand = _make_hand(
            gesture="swipe_left",
            gesture_type="dynamic",
            confidence=0.68,
            static_gesture="open_palm",
            dynamic_gesture="swipe_left",
            palm_facing="camera",
        )
        res = engine.enhance(_make_output(right=hand), active_mode="gesture_os")
        assert res.output.right_hand is not None
        self.assertEqual(res.output.right_hand.gesture, "unknown")  # 0.68*0.95 < 0.75
        self.assertEqual(len(res.conflicts), 1)
        self.assertEqual(res.conflicts[0].winner, "open_palm")


if __name__ == "__main__":
    unittest.main()
