"""Unit tests for the Click System module."""

import unittest
from typing import List

from src.gesture_os import ClickConfig, ClickController
from src.tracking import TrackedHandsFrame
from tests.test_finger_detector import _build_synthetic_hand


class _MockClickBackend:
    def __init__(self) -> None:
        self.events: List[str] = []

    def left_click(self) -> None:
        self.events.append("left")

    def double_click(self) -> None:
        self.events.append("double")

    def right_click(self) -> None:
        self.events.append("right")


def _pinch_frame(
    pinch_index: bool = False,
    pinch_middle: bool = False,
    hand_side: str = "Right",
) -> TrackedHandsFrame:
    hand = _build_synthetic_hand(
        hand_side, extended_fingers=("thumb", "index", "middle", "ring", "pinky")
    )
    pts = list(hand.landmarks)
    if pinch_index:
        t = pts[4]
        pts[8] = type(t)(8, t.x + 0.01, t.y, t.z, t.pixel_x, t.pixel_y)
    if pinch_middle:
        t = pts[4]
        pts[12] = type(t)(12, t.x + 0.01, t.y, t.z, t.pixel_x, t.pixel_y)
    return TrackedHandsFrame(
        hands=(type(hand)(0, hand_side, 0.95, tuple(pts)),)
    )


class TestClickController(unittest.TestCase):
    """Tests for pinch confirmation, hysteresis, double-click, and right-click."""

    def test_single_frame_glitch_prevented_and_confirmed_click_fires(self) -> None:
        backend = _MockClickBackend()
        ctrl = ClickController(
            ClickConfig(confirm_frames=2, cooldown_sec=0.3, double_click_window_sec=0.5),
            backend=backend,
        )

        # Single-frame pinch -> ignored (accidental click prevention)
        self.assertIsNone(ctrl.process_frame(_pinch_frame(pinch_index=True), 0.1))
        self.assertEqual(backend.events, [])

        # Second consecutive pinch frame -> fires left_click
        self.assertEqual(
            ctrl.process_frame(_pinch_frame(pinch_index=True), 0.15), "left_click"
        )
        self.assertEqual(backend.events, ["left"])

        # Holding pinch does NOT re-fire until released past hysteresis
        self.assertIsNone(ctrl.process_frame(_pinch_frame(pinch_index=True), 0.6))
        self.assertEqual(backend.events, ["left"])

        # Release and pinch again within double_click_window_sec -> double_click
        ctrl.process_frame(_pinch_frame(pinch_index=False), 0.45)
        ctrl.process_frame(_pinch_frame(pinch_index=True), 0.50)
        res = ctrl.process_frame(_pinch_frame(pinch_index=True), 0.55)
        self.assertEqual(res, "double_click")
        self.assertEqual(backend.events, ["left", "double"])

    def test_right_click_via_middle_pinch_and_threshold_adjustment(self) -> None:
        backend = _MockClickBackend()
        ctrl = ClickController(ClickConfig(confirm_frames=2), backend=backend)
        ctrl.set_pinch_threshold(0.32)
        self.assertAlmostEqual(ctrl.config.pinch_threshold, 0.32)

        ctrl.process_frame(_pinch_frame(pinch_middle=True), 1.0)
        res = ctrl.process_frame(_pinch_frame(pinch_middle=True), 1.05)
        self.assertEqual(res, "right_click")
        self.assertEqual(backend.events, ["right"])


if __name__ == "__main__":
    unittest.main()
