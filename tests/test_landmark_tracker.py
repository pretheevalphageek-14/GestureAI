"""Unit tests for the Landmark Extraction module."""

import unittest
from types import SimpleNamespace

from src.tracking import LANDMARKS_PER_HAND, LandmarkTracker
from src.vision import DetectedHand


def _make_raw_landmarks(x_offset: float = 0.25, y_offset: float = 0.5) -> SimpleNamespace:
    points = [
        SimpleNamespace(
            x=x_offset + idx * 0.01,
            y=y_offset + idx * 0.005,
            z=-0.01 * idx,
        )
        for idx in range(LANDMARKS_PER_HAND)
    ]
    return SimpleNamespace(landmark=points)


class TestLandmarkTracker(unittest.TestCase):
    """Tests for extracting 21 landmarks per hand (42 total for dual hands)."""

    def test_extract_dual_hands_42_landmarks(self) -> None:
        # Intentionally place Left hand on the right side (x=0.8) and Right hand
        # on the left side (x=0.1) to verify handedness does not depend on X position.
        detected = [
            DetectedHand(
                hand_index=0,
                handedness="Left",
                confidence=0.95,
                raw_landmarks=_make_raw_landmarks(x_offset=0.80, y_offset=0.20),
            ),
            DetectedHand(
                hand_index=1,
                handedness="Right",
                confidence=0.92,
                raw_landmarks=_make_raw_landmarks(x_offset=0.10, y_offset=0.40),
            ),
        ]

        tracker = LandmarkTracker()
        result = tracker.extract(detected, frame_width=1280, frame_height=720)

        self.assertEqual(len(result.hands), 2)
        self.assertEqual(result.total_landmarks, 42)
        self.assertIsNotNone(result.left_hand)
        self.assertIsNotNone(result.right_hand)
        self.assertEqual(result.left_hand.hand_index, 0)
        self.assertEqual(result.right_hand.hand_index, 1)

        wrist_left = result.left_hand.get_landmark(0)
        self.assertEqual(wrist_left.landmark_id, 0)
        self.assertEqual(wrist_left.pixel, (int(0.80 * 1280), int(0.20 * 720)))
        self.assertAlmostEqual(wrist_left.normalized[2], 0.0)

    def test_pixel_coordinates_clamped_to_frame_bounds(self) -> None:
        raw = _make_raw_landmarks(x_offset=-0.1, y_offset=1.2)
        detected = [
            DetectedHand(
                hand_index=0,
                handedness="Right",
                confidence=0.9,
                raw_landmarks=raw,
            )
        ]

        tracker = LandmarkTracker()
        result = tracker.extract(detected, frame_width=640, frame_height=480)
        lm0 = result.hands[0].get_landmark(0)

        self.assertEqual(lm0.pixel_x, 0)
        self.assertEqual(lm0.pixel_y, 479)

    def test_invalid_landmark_count_raises_value_error(self) -> None:
        bad_raw = SimpleNamespace(landmark=[SimpleNamespace(x=0.5, y=0.5, z=0.0)])
        detected = [
            DetectedHand(
                hand_index=0,
                handedness="Left",
                confidence=0.9,
                raw_landmarks=bad_raw,
            )
        ]
        tracker = LandmarkTracker()
        with self.assertRaises(ValueError):
            tracker.extract(detected, frame_width=640, frame_height=480)


if __name__ == "__main__":
    unittest.main()
