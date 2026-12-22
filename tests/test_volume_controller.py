"""Unit tests for the Volume Control module."""

import unittest
from typing import List, Tuple

from src.gesture_os import GestureOSDispatcher, VolumeConfig, VolumeController
from src.tracking import TrackedHandsFrame
from tests.test_finger_detector import _build_synthetic_hand
from tests.test_gesture_os_core import _stab


class _MockVolumeBackend:
    def __init__(self) -> None:
        self.calls: List[Tuple[str, int]] = []

    def volume_up(self, steps: int = 1) -> None:
        self.calls.append(("up", steps))

    def volume_down(self, steps: int = 1) -> None:
        self.calls.append(("down", steps))

    def toggle_mute(self) -> None:
        self.calls.append(("mute", 1))


def _pinch_spread_frame(gap: float) -> TrackedHandsFrame:
    hand = _build_synthetic_hand("Left", extended_fingers=("thumb", "index"))
    pts = list(hand.landmarks)
    t = pts[4]
    pts[8] = type(t)(8, t.x + gap, t.y, t.z, t.pixel_x, t.pixel_y)
    return TrackedHandsFrame(hands=(type(hand)(0, "Left", 0.95, tuple(pts)),))


class TestVolumeController(unittest.TestCase):
    """Tests for discrete volume actions, mute, and continuous pinch adjustment."""

    def test_discrete_volume_and_mute_via_dispatcher(self) -> None:
        backend = _MockVolumeBackend()
        ctrl = VolumeController(backend=backend)
        disp = GestureOSDispatcher()
        disp.enable()
        disp.registry.register("vol_up", ctrl.handle_volume_up)
        disp.registry.register("vol_down", ctrl.handle_volume_down)
        disp.registry.register("vol_mute", ctrl.handle_mute)

        disp.add_mapping("thumbs_up", "vol_up", cooldown_sec=0.0, debounce_sec=0.0, params={"steps": 2})
        disp.add_mapping("thumbs_down", "vol_down", cooldown_sec=0.0, debounce_sec=0.0)
        disp.add_mapping("closed_fist", "vol_mute", cooldown_sec=0.0, debounce_sec=0.0)

        disp.process(_stab("thumbs_up", ts=1.0, started=(("Left", "thumbs_up"),)))
        disp.process(_stab("thumbs_down", ts=2.0, started=(("Left", "thumbs_down"),)))
        disp.process(_stab("closed_fist", ts=3.0, started=(("Left", "closed_fist"),)))

        self.assertEqual(backend.calls, [("up", 2), ("down", 1), ("mute", 1)])

    def test_continuous_pinch_volume_adjustment(self) -> None:
        backend = _MockVolumeBackend()
        ctrl = VolumeController(VolumeConfig(active_hand="Left"), backend=backend)

        # Anchor at low spread, then open wide -> volume_up
        ctrl.update_continuous_from_frame(_pinch_spread_frame(0.05))
        pct = ctrl.update_continuous_from_frame(_pinch_spread_frame(0.22))
        self.assertGreater(pct, 80)
        self.assertEqual(backend.calls[0][0], "up")


if __name__ == "__main__":
    unittest.main()
