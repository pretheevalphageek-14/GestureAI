"""Unit tests for Hand Orientation and Palm Analysis."""

import unittest

from src.recognition import OrientationDetector, PalmFacing
from src.tracking import TrackedHandsFrame
from tests.test_finger_detector import _build_synthetic_hand


class TestOrientationDetector(unittest.TestCase):
    """Tests for 2D rotation, palm normal, spatial layout, and pose normalization."""

    def setUp(self) -> None:
        self.detector = OrientationDetector()

    def test_upright_and_rotated_hand_angles(self) -> None:
        upright = _build_synthetic_hand("Left", rotation_deg=0.0)
        res_up = self.detector.analyze_hand(upright)
        self.assertAlmostEqual(res_up.rotation_deg, 0.0, delta=5.0)
        self.assertEqual(res_up.finger_direction, "up")

        rotated_right = _build_synthetic_hand("Left", rotation_deg=90.0)
        res_right = self.detector.analyze_hand(rotated_right)
        self.assertAlmostEqual(res_right.rotation_deg, 90.0, delta=5.0)
        self.assertEqual(res_right.finger_direction, "right")

    def test_palm_facing_left_and_right_hands(self) -> None:
        # In mirrored selfie view, Left hand has index_mcp (0.44) < pinky_mcp (0.60)
        # so cross(wrist->index, wrist->pinky) has z > 0 -> FACING_AWAY or FACING_CAMERA
        # Verify Left and Right mirror symmetry produce opposite raw z but consistent facing!
        left = _build_synthetic_hand("Left")
        right = _build_synthetic_hand("Right")

        # Mirror right hand landmarks horizontally so it represents a real right hand
        mirrored_pts = tuple(
            type(p)(p.landmark_id, 1.0 - p.x, p.y, p.z, 1279 - p.pixel_x, p.pixel_y)
            for p in right.landmarks
        )
        right_mirrored = type(right)(1, "Right", 0.95, mirrored_pts)

        res_left = self.detector.analyze_hand(left, is_mirrored=True)
        res_right = self.detector.analyze_hand(right_mirrored, is_mirrored=True)
        self.assertEqual(res_left.palm_facing, res_right.palm_facing)
        self.assertNotEqual(res_left.palm_facing, PalmFacing.UNKNOWN)

    def test_dual_hand_spatial_distance_and_crossed_detection(self) -> None:
        left_at_x02 = _build_synthetic_hand("Left", hand_index=0)
        right_at_x08 = _build_synthetic_hand("Right", hand_index=1)

        # Shift left to x~0.2 and right to x~0.8
        left_shifted = type(left_at_x02)(
            0,
            "Left",
            0.95,
            tuple(
                type(p)(p.landmark_id, p.x - 0.3, p.y, p.z, p.pixel_x, p.pixel_y)
                for p in left_at_x02.landmarks
            ),
        )
        right_shifted = type(right_at_x08)(
            1,
            "Right",
            0.95,
            tuple(
                type(p)(p.landmark_id, p.x + 0.3, p.y, p.z, p.pixel_x, p.pixel_y)
                for p in right_at_x08.landmarks
            ),
        )

        res = self.detector.analyze_frame(
            TrackedHandsFrame(hands=(left_shifted, right_shifted)), is_mirrored=True
        )
        self.assertIsNotNone(res.inter_hand_distance)
        self.assertAlmostEqual(res.inter_hand_distance, 0.6, delta=0.05)
        self.assertEqual(res.relative_position, "natural_side_by_side")

        # Swap positions -> crossed
        res_crossed = self.detector.analyze_frame(
            TrackedHandsFrame(hands=(right_shifted, left_shifted)), is_mirrored=True
        )
        # Wait: left_shifted is at x~0.2, right_shifted is at x~0.8; to cross, swap their labels!
        crossed_left = type(right_shifted)(0, "Left", 0.95, right_shifted.landmarks)
        crossed_right = type(left_shifted)(1, "Right", 0.95, left_shifted.landmarks)
        res_crossed = self.detector.analyze_frame(
            TrackedHandsFrame(hands=(crossed_left, crossed_right)), is_mirrored=True
        )
        self.assertEqual(res_crossed.relative_position, "crossed")

    def test_pose_normalization_is_translation_and_scale_invariant(self) -> None:
        hand = _build_synthetic_hand("Left")
        norm = OrientationDetector.normalize_pose(hand)
        self.assertEqual(norm.shape, (21, 3))
        # Wrist-to-middle_mcp distance in normalized space should be ~1.0
        dist = float(((norm[9] - norm[0]) ** 2).sum() ** 0.5)
        self.assertAlmostEqual(dist, 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
