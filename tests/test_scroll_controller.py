"""Unit tests for the Scrolling module."""

import unittest
from typing import List

from src.gesture_os import ScrollConfig, ScrollController
from src.tracking import TrackedHandsFrame
from tests.test_finger_detector import _build_synthetic_hand


class _MockScrollBackend:
    def __init__(self) -> None:
        self.vertical: List[int] = []
        self.horizontal: List[int] = []

    def scroll_vertical(self, delta: int) -> None:
        self.vertical.append(delta)

    def scroll_horizontal(self, delta: int) -> None:
        self.horizontal.append(delta)


def _moved_frame(dx: float = 0.0, dy: float = 0.0) -> TrackedHandsFrame:
    hand = _build_synthetic_hand("Right", extended_fingers=("index", "middle"))
    pts = tuple(
        type(p)(p.landmark_id, p.x + dx, p.y + dy, p.z, p.pixel_x, p.pixel_y)
        for p in hand.landmarks
    )
    return TrackedHandsFrame(hands=(type(hand)(0, "Right", 0.95, pts),))


class TestScrollController(unittest.TestCase):
    """Tests for vertical/horizontal scrolling, deadzone, speed, and activation."""

    def test_vertical_and_horizontal_scrolling_with_activation_gate(self) -> None:
        backend = _MockScrollBackend()
        ctrl = ScrollController(
            ScrollConfig(scroll_speed=1000.0, smoothing_alpha=1.0, deadzone=0.01, cooldown_sec=0.0),
            backend=backend,
        )

        # Inactive gesture -> no scroll
        self.assertEqual(ctrl.process(_moved_frame(), "open_palm", 0.0), (0, 0))

        # Anchor frame
        self.assertEqual(ctrl.process(_moved_frame(0.0, 0.0), "peace_sign", 0.1), (0, 0))

        # Move hand up (dy = -0.1) and right (dx = +0.05)
        h, v = ctrl.process(_moved_frame(0.05, -0.10), "peace_sign", 0.2)
        self.assertEqual(v, 100)
        self.assertEqual(h, 50)
        self.assertEqual(backend.vertical, [100])
        self.assertEqual(backend.horizontal, [50])


if __name__ == "__main__":
    unittest.main()
