"""Integration tests for the Unified Gesture Classification Engine."""

import unittest

from src.recognition import UnifiedGestureClassifier
from src.tracking import TrackedHandsFrame
from tests.test_dynamic_gesture import _shifted_hand
from tests.test_finger_detector import _build_synthetic_hand


class TestUnifiedGestureClassifier(unittest.TestCase):
    """End-to-end tests coordinating all Phase 2 modules."""

    def test_empty_frame_returns_zero_hands_and_no_combined_gesture(self) -> None:
        classifier = UnifiedGestureClassifier()
        out = classifier.classify(TrackedHandsFrame(hands=()), timestamp=0.0)
        self.assertEqual(out.hands_detected, 0)
        self.assertEqual(out.combined_finger_count, 0)
        self.assertIsNone(out.left_hand)
        self.assertIsNone(out.right_hand)
        self.assertFalse(out.combined_gesture.detected)

    def test_dual_hand_static_classification_and_schema(self) -> None:
        classifier = UnifiedGestureClassifier()
        left = _build_synthetic_hand(
            "Left", hand_index=0, extended_fingers=("index", "middle")
        )
        right = _build_synthetic_hand(
            "Right",
            hand_index=1,
            extended_fingers=("thumb", "index", "middle", "ring", "pinky"),
        )
        out = classifier.classify(TrackedHandsFrame(hands=(left, right)), timestamp=0.1)

        self.assertEqual(out.hands_detected, 2)
        self.assertEqual(out.combined_finger_count, 7)
        self.assertIsNotNone(out.left_hand)
        self.assertIsNotNone(out.right_hand)
        self.assertEqual(out.left_hand.gesture, "peace_sign")
        self.assertEqual(out.left_hand.gesture_type, "static")
        self.assertEqual(out.right_hand.gesture, "open_palm")
        self.assertTrue(out.combined_gesture.detected)
        self.assertEqual(out.combined_gesture.name, "different_hand_gestures")

        payload = out.to_dict()
        self.assertIn("timestamp", payload)
        self.assertIn("processing_time_ms", payload)
        self.assertEqual(payload["left_hand"]["gesture"], "peace_sign")
        self.assertEqual(payload["right_hand"]["finger_count"], 5)

    def test_dynamic_gesture_prioritized_over_static_pose(self) -> None:
        classifier = UnifiedGestureClassifier()
        saw_dynamic = False
        for i in range(10):
            hand = _shifted_hand("Left", dx=i * 0.04)
            out = classifier.classify(
                TrackedHandsFrame(hands=(hand,)), timestamp=i * 0.03
            )
            if out.left_hand and out.left_hand.gesture_type == "dynamic":
                self.assertEqual(out.left_hand.gesture, "swipe_right")
                saw_dynamic = True
                break
        self.assertTrue(saw_dynamic)


if __name__ == "__main__":
    unittest.main()
