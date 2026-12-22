"""Unit tests for the Dynamic Gesture Recognition module."""

import math
import unittest
from typing import Optional

from config.settings import DynamicGestureConfig
from src.recognition import DynamicGestureRecognizer
from src.tracking import TrackedHandsFrame
from tests.test_finger_detector import _build_synthetic_hand


def _shifted_hand(
    side: str = "Left",
    dx: float = 0.0,
    dy: float = 0.0,
    scale: float = 1.0,
    pinch: bool = False,
):
    base = _build_synthetic_hand(
        side,
        hand_index=0 if side == "Left" else 1,
        extended_fingers=("thumb", "index", "middle", "ring", "pinky"),
    )
    pts = []
    for p in base.landmarks:
        nx = 0.5 + (p.x - 0.5) * scale + dx
        ny = 0.6 + (p.y - 0.6) * scale + dy
        pts.append(type(p)(p.landmark_id, nx, ny, p.z, p.pixel_x, p.pixel_y))
    if pinch:
        idx = pts[8]
        pts[4] = type(idx)(4, idx.x - 0.01, idx.y, idx.z, idx.pixel_x, idx.pixel_y)
    return type(base)(base.hand_index, side, 0.95, tuple(pts))


class TestDynamicGestureRecognizer(unittest.TestCase):
    """Tests for temporal dynamic gestures, cooldown, tracking loss, and dual hands."""

    def test_single_frame_never_completes_dynamic_gesture(self) -> None:
        rec = DynamicGestureRecognizer()
        res = rec.update_frame(TrackedHandsFrame(hands=(_shifted_hand("Left"),)), 0.0)
        self.assertIsNotNone(res["Left"])
        self.assertFalse(res["Left"].detected)
        self.assertFalse(res["Left"].completed)

    def test_all_four_swipe_directions(self) -> None:
        cases = [
            ("swipe_right", 0.04, 0.0),
            ("swipe_left", -0.04, 0.0),
            ("swipe_down", 0.0, 0.04),
            ("swipe_up", 0.0, -0.04),
        ]
        for expected, step_x, step_y in cases:
            rec = DynamicGestureRecognizer(DynamicGestureConfig(smoothing_alpha=1.0))
            triggered: Optional[str] = None
            for i in range(10):
                hand = _shifted_hand("Left", dx=i * step_x, dy=i * step_y)
                res = rec.update_frame(TrackedHandsFrame(hands=(hand,)), i * 0.03)
                if res["Left"] and res["Left"].completed:
                    triggered = res["Left"].gesture
                    break
            self.assertEqual(triggered, expected)

    def test_wave_gesture(self) -> None:
        rec = DynamicGestureRecognizer(DynamicGestureConfig(smoothing_alpha=1.0))
        xs = [0.0, 0.06, 0.12, 0.06, 0.0, -0.06, -0.12, -0.06, 0.0, 0.06, 0.12]
        triggered = None
        for i, dx in enumerate(xs):
            res = rec.update_frame(
                TrackedHandsFrame(hands=(_shifted_hand("Right", dx=dx),)), i * 0.05
            )
            if res["Right"] and res["Right"].completed:
                triggered = res["Right"].gesture
        self.assertEqual(triggered, "wave")

    def test_circular_clockwise_and_anticlockwise(self) -> None:
        for clockwise, expected in (
            (True, "circular_clockwise"),
            (False, "circular_anticlockwise"),
        ):
            rec = DynamicGestureRecognizer(DynamicGestureConfig(smoothing_alpha=1.0))
            triggered = None
            for i in range(15):
                theta = (1 if clockwise else -1) * (2.0 * math.pi * i / 14.0)
                hand = _shifted_hand(
                    "Left", dx=0.12 * math.cos(theta), dy=0.12 * math.sin(theta)
                )
                res = rec.update_frame(TrackedHandsFrame(hands=(hand,)), i * 0.04)
                if res["Left"] and res["Left"].completed:
                    triggered = res["Left"].gesture
                    break
            self.assertEqual(triggered, expected)

    def test_pinch_and_release(self) -> None:
        rec = DynamicGestureRecognizer(DynamicGestureConfig(smoothing_alpha=1.0))
        triggered = None
        for i in range(8):
            is_pinch = 2 <= i <= 5
            hand = _shifted_hand("Left", pinch=is_pinch)
            res = rec.update_frame(TrackedHandsFrame(hands=(hand,)), i * 0.05)
            if res["Left"] and res["Left"].completed:
                triggered = res["Left"].gesture
        self.assertEqual(triggered, "pinch_and_release")

    def test_hand_approaching_and_moving_away(self) -> None:
        rec_in = DynamicGestureRecognizer(DynamicGestureConfig(smoothing_alpha=1.0))
        trig_in = None
        for i in range(8):
            hand = _shifted_hand("Right", scale=0.8 + i * 0.08)
            res = rec_in.update_frame(TrackedHandsFrame(hands=(hand,)), i * 0.05)
            if res["Right"] and res["Right"].completed:
                trig_in = res["Right"].gesture
                break
        self.assertEqual(trig_in, "hand_approaching")

        rec_out = DynamicGestureRecognizer(DynamicGestureConfig(smoothing_alpha=1.0))
        trig_out = None
        for i in range(8):
            hand = _shifted_hand("Right", scale=1.4 - i * 0.08)
            res = rec_out.update_frame(TrackedHandsFrame(hands=(hand,)), i * 0.05)
            if res["Right"] and res["Right"].completed:
                trig_out = res["Right"].gesture
                break
        self.assertEqual(trig_out, "hand_moving_away")

    def test_dual_hand_independent_dynamic_gestures_and_tracking_loss(self) -> None:
        rec = DynamicGestureRecognizer(
            DynamicGestureConfig(smoothing_alpha=1.0, max_missing_frames=2)
        )
        left_trig = None
        right_trig = None
        wave_xs = [0.0, 0.06, 0.12, 0.06, 0.0, -0.06, -0.12, -0.06, 0.0, 0.06, 0.12]
        for i in range(11):
            left = _shifted_hand("Left", dx=i * 0.03)
            # Simulate 1-frame temporary drop of Right hand at frame 4
            hands = (left,) if i == 4 else (left, _shifted_hand("Right", dx=wave_xs[i]))
            res = rec.update_frame(TrackedHandsFrame(hands=hands), i * 0.05)
            if res["Left"] and res["Left"].completed:
                left_trig = res["Left"].gesture
            if res["Right"] and res["Right"].completed:
                right_trig = res["Right"].gesture

        self.assertEqual(left_trig, "swipe_right")
        self.assertEqual(right_trig, "wave")


if __name__ == "__main__":
    unittest.main()
