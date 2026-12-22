"""Unit tests for the Virtual Mouse module."""

import unittest
from typing import List, Tuple

from src.gesture_os import GestureOSDispatcher, VirtualMouse, VirtualMouseConfig
from src.tracking import TrackedHandsFrame
from tests.test_finger_detector import _build_synthetic_hand
from tests.test_gesture_os_core import _stab


class _MockMouseBackend:
    def __init__(self, width: int = 1920, height: int = 1080) -> None:
        self.width = width
        self.height = height
        self.moves: List[Tuple[int, int]] = []

    def get_screen_size(self) -> Tuple[int, int]:
        return self.width, self.height

    def move_cursor(self, x: int, y: int) -> None:
        self.moves.append((x, y))


class TestVirtualMouse(unittest.TestCase):
    """Tests for calibration, boundary clamping, smoothing, and hand selection."""

    def test_calibration_mapping_and_boundary_clamping(self) -> None:
        backend = _MockMouseBackend(1920, 1080)
        vm = VirtualMouse(
            VirtualMouseConfig(
                x_min=0.2, x_max=0.8, y_min=0.2, y_max=0.8, smoothing_alpha=1.0
            ),
            backend=backend,
        )

        # Center of calibration box -> center of screen
        x, y = vm.move_to_normalized(0.5, 0.5)
        self.assertAlmostEqual(x, 960, delta=2)
        self.assertAlmostEqual(y, 540, delta=2)

        # Out-of-bounds -> clamped to screen edges
        self.assertEqual(vm.move_to_normalized(0.0, 0.0), (0, 0))
        self.assertEqual(vm.move_to_normalized(1.0, 1.0), (1919, 1079))

    def test_smoothing_and_left_right_hand_selection(self) -> None:
        backend = _MockMouseBackend(1000, 1000)
        vm = VirtualMouse(
            VirtualMouseConfig(
                active_hand="Left",
                x_min=0.0,
                x_max=1.0,
                y_min=0.0,
                y_max=1.0,
                smoothing_alpha=0.5,
            ),
            backend=backend,
        )
        left = _build_synthetic_hand("Left", 0, ("index",))
        right = _build_synthetic_hand("Right", 1, ("index",))
        frame = TrackedHandsFrame(hands=(left, right))

        pos1 = vm.update_from_frame(frame)
        self.assertIsNotNone(pos1)

        # Switch to Right hand
        vm.set_active_hand("Right")
        pos2 = vm.update_from_frame(TrackedHandsFrame(hands=(left,)))
        self.assertIsNone(pos2)  # Right hand missing

    def test_dispatcher_integration(self) -> None:
        backend = _MockMouseBackend(1920, 1080)
        vm = VirtualMouse(backend=backend)
        disp = GestureOSDispatcher()
        disp.enable()
        disp.registry.register("cursor_move", vm.handle_action)
        disp.add_mapping(
            "pointing",
            "cursor_move",
            target="Right",
            trigger_on="held",
            cooldown_sec=0.0,
            debounce_sec=0.0,
        )

        frame = TrackedHandsFrame(hands=(_build_synthetic_hand("Right", 0, ("index",)),))
        res = disp.process(_stab(right_g="pointing", ts=1.0), tracked_frame=frame)
        self.assertEqual(len(res), 1)
        self.assertTrue(res[0].executed)
        self.assertEqual(len(backend.moves), 1)


if __name__ == "__main__":
    unittest.main()
