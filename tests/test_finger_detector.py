"""Unit tests for the Finger State Detection Engine."""

import math
import unittest
from typing import Dict, Iterable, Tuple

from src.recognition import FINGER_NAMES, FingerState, FingerStateDetector
from src.tracking import HandLandmarks, LandmarkPoint, TrackedHandsFrame


def _rotate_points(
    coords: Dict[int, Tuple[float, float, float]],
    angle_deg: float,
    origin: Tuple[float, float] = (0.5, 0.5),
) -> Dict[int, Tuple[float, float, float]]:
    """Rotate 2D (x, y) coordinates around origin to test rotation invariance."""
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    ox, oy = origin
    rotated: Dict[int, Tuple[float, float, float]] = {}
    for idx, (x, y, z) in coords.items():
        dx, dy = x - ox, y - oy
        nx = ox + dx * cos_a - dy * sin_a
        ny = oy + dx * sin_a + dy * cos_a
        rotated[idx] = (nx, ny, z)
    return rotated


def _build_synthetic_hand(
    handedness: str = "Left",
    hand_index: int = 0,
    extended_fingers: Iterable[str] = (),
    partial_fingers: Iterable[str] = (),
    rotation_deg: float = 0.0,
) -> HandLandmarks:
    """Create a geometrically realistic 21-landmark hand for testing."""
    extended = set(extended_fingers)
    partial = set(partial_fingers)

    # Base palm centered around (0.5, 0.7)
    coords: Dict[int, Tuple[float, float, float]] = {
        0: (0.50, 0.75, 0.0),  # Wrist
        1: (0.43, 0.70, 0.0),  # Thumb CMC
        2: (0.39, 0.64, 0.0),  # Thumb MCP
        5: (0.44, 0.55, 0.0),  # Index MCP
        9: (0.50, 0.54, 0.0),  # Middle MCP (palm_scale = 0.21)
        13: (0.55, 0.55, 0.0),  # Ring MCP
        17: (0.60, 0.57, 0.0),  # Pinky MCP
    }

    # Thumb geometry
    if "thumb" in extended:
        coords[3] = (0.34, 0.58, 0.0)
        coords[4] = (0.29, 0.52, 0.0)
    elif "thumb" in partial:
        coords[3] = (0.36, 0.58, 0.0)
        coords[4] = (0.36, 0.52, 0.0)
    else:  # folded across palm
        coords[3] = (0.44, 0.60, 0.0)
        coords[4] = (0.48, 0.59, 0.0)

    # Non-thumb fingers: (name, mcp_id, x_pos)
    finger_specs = [
        ("index", 5, 0.44),
        ("middle", 9, 0.50),
        ("ring", 13, 0.55),
        ("pinky", 17, 0.60),
    ]
    for name, mcp_id, x_pos in finger_specs:
        pip_id, dip_id, tip_id = mcp_id + 1, mcp_id + 2, mcp_id + 3
        mcp_y = coords[mcp_id][1]
        if name in extended:
            coords[pip_id] = (x_pos, mcp_y - 0.07, 0.0)
            coords[dip_id] = (x_pos, mcp_y - 0.13, 0.0)
            coords[tip_id] = (x_pos, mcp_y - 0.19, 0.0)
        elif name in partial:
            coords[pip_id] = (x_pos, mcp_y - 0.06, 0.0)
            coords[dip_id] = (x_pos, mcp_y - 0.09, -0.05)
            coords[tip_id] = (x_pos, mcp_y - 0.08, -0.08)
        else:  # folded into palm
            coords[pip_id] = (x_pos, mcp_y - 0.05, 0.0)
            coords[dip_id] = (x_pos, mcp_y + 0.01, -0.04)
            coords[tip_id] = (x_pos, mcp_y + 0.06, -0.02)

    if rotation_deg != 0.0:
        coords = _rotate_points(coords, rotation_deg)

    points = tuple(
        LandmarkPoint(
            landmark_id=i,
            x=coords[i][0],
            y=coords[i][1],
            z=coords[i][2],
            pixel_x=int(max(0, min(1279, coords[i][0] * 1280))),
            pixel_y=int(max(0, min(719, coords[i][1] * 720))),
        )
        for i in range(21)
    )
    return HandLandmarks(
        hand_index=hand_index,
        handedness=handedness,
        confidence=0.95,
        landmarks=points,
    )


class TestFingerStateDetector(unittest.TestCase):
    """Tests for rotation-invariant, dual-hand finger state detection."""

    def setUp(self) -> None:
        self.detector = FingerStateDetector()

    def test_all_fingers_extended(self) -> None:
        hand = _build_synthetic_hand("Left", extended_fingers=FINGER_NAMES)
        result = self.detector.detect_hand(hand)
        for name in FINGER_NAMES:
            self.assertEqual(result.fingers[name], FingerState.EXTENDED)
            self.assertGreater(result.confidences[name], 0.6)

    def test_all_fingers_folded(self) -> None:
        hand = _build_synthetic_hand("Right", extended_fingers=())
        result = self.detector.detect_hand(hand)
        for name in FINGER_NAMES:
            self.assertEqual(result.fingers[name], FingerState.FOLDED)
            self.assertGreater(result.confidences[name], 0.6)

    def test_one_finger_extended_at_a_time(self) -> None:
        for target in FINGER_NAMES:
            hand = _build_synthetic_hand("Left", extended_fingers=(target,))
            result = self.detector.detect_hand(hand)
            for name in FINGER_NAMES:
                expected = FingerState.EXTENDED if name == target else FingerState.FOLDED
                self.assertEqual(
                    result.fingers[name],
                    expected,
                    f"Failed when only {target} extended (got {name}={result.fingers[name]})",
                )

    def test_partially_extended_finger_classification(self) -> None:
        hand = _build_synthetic_hand(
            "Right",
            extended_fingers=("index",),
            partial_fingers=("middle", "thumb"),
        )
        result = self.detector.detect_hand(hand)
        self.assertEqual(result.fingers["index"], FingerState.EXTENDED)
        self.assertEqual(result.fingers["middle"], FingerState.PARTIALLY_EXTENDED)
        self.assertEqual(result.fingers["thumb"], FingerState.PARTIALLY_EXTENDED)
        self.assertEqual(result.fingers["ring"], FingerState.FOLDED)

    def test_rotation_invariance_90_and_180_degrees(self) -> None:
        for angle in (90.0, -90.0, 180.0):
            hand = _build_synthetic_hand(
                "Left",
                extended_fingers=("thumb", "index", "middle"),
                rotation_deg=angle,
            )
            result = self.detector.detect_hand(hand)
            self.assertEqual(result.fingers["thumb"], FingerState.EXTENDED)
            self.assertEqual(result.fingers["index"], FingerState.EXTENDED)
            self.assertEqual(result.fingers["middle"], FingerState.EXTENDED)
            self.assertEqual(result.fingers["ring"], FingerState.FOLDED)
            self.assertEqual(result.fingers["pinky"], FingerState.FOLDED)

    def test_dual_hands_simultaneous_independent_detection(self) -> None:
        left = _build_synthetic_hand(
            "Left", hand_index=0, extended_fingers=("thumb", "index", "middle")
        )
        right = _build_synthetic_hand(
            "Right", hand_index=1, extended_fingers=("index", "pinky")
        )
        frame = TrackedHandsFrame(hands=(left, right))
        results = self.detector.detect_frame(frame)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].hand, "Left")
        self.assertEqual(results[0].fingers["thumb"], FingerState.EXTENDED)
        self.assertEqual(results[0].fingers["ring"], FingerState.FOLDED)

        self.assertEqual(results[1].hand, "Right")
        self.assertEqual(results[1].fingers["index"], FingerState.EXTENDED)
        self.assertEqual(results[1].fingers["pinky"], FingerState.EXTENDED)
        self.assertEqual(results[1].fingers["middle"], FingerState.FOLDED)

        serialized = results[0].to_dict()
        self.assertEqual(serialized["hand"], "Left")
        self.assertEqual(serialized["fingers"]["index"], "extended")

    def test_off_frame_finger_returns_unknown(self) -> None:
        hand = _build_synthetic_hand("Left", extended_fingers=FINGER_NAMES)
        # Move index tip (id 8) outside visible frame bounds
        modified = list(hand.landmarks)
        modified[8] = LandmarkPoint(8, 1.25, 0.2, 0.0, 1279, 144)
        clipped_hand = HandLandmarks(0, "Left", 0.9, tuple(modified))

        result = self.detector.detect_hand(clipped_hand)
        self.assertEqual(result.fingers["index"], FingerState.UNKNOWN)
        self.assertEqual(result.confidences["index"], 0.0)
        self.assertEqual(result.fingers["middle"], FingerState.EXTENDED)


if __name__ == "__main__":
    unittest.main()
