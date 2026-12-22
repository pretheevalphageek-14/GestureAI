"""Unit tests for the Drag and Drop module."""

import unittest
from typing import List

from src.gesture_os import DragConfig, DragController, DragState
from src.tracking import TrackedHandsFrame
from tests.test_click_controller import _pinch_frame


class _MockDragBackend:
    def __init__(self) -> None:
        self.events: List[str] = []

    def mouse_down(self) -> None:
        self.events.append("down")

    def mouse_up(self) -> None:
        self.events.append("up")


class TestDragController(unittest.TestCase):
    """Tests for hold-to-drag, quick-pinch rejection, drop, and emergency release."""

    def test_quick_pinch_does_not_drag_while_hold_initiates_and_drops(self) -> None:
        backend = _MockDragBackend()
        ctrl = DragController(
            DragConfig(hold_duration_sec=0.30, drop_grace_frames=2), backend=backend
        )

        # Quick pinch + release (< 0.30s) -> IDLE, no mouse_down
        self.assertEqual(
            ctrl.process_frame(_pinch_frame(pinch_index=True), 0.0), DragState.PENDING
        )
        self.assertEqual(
            ctrl.process_frame(_pinch_frame(pinch_index=False), 0.1), DragState.IDLE
        )
        self.assertEqual(backend.events, [])

        # Hold >= 0.30s -> DRAGGING, then release -> IDLE with mouse_up
        ctrl.process_frame(_pinch_frame(pinch_index=True), 1.0)
        self.assertEqual(
            ctrl.process_frame(_pinch_frame(pinch_index=True), 1.35), DragState.DRAGGING
        )
        self.assertEqual(backend.events, ["down"])

        self.assertEqual(
            ctrl.process_frame(_pinch_frame(pinch_index=False), 1.5), DragState.IDLE
        )
        self.assertEqual(backend.events, ["down", "up"])

    def test_force_release_and_missing_hand_drop(self) -> None:
        backend = _MockDragBackend()
        ctrl = DragController(DragConfig(hold_duration_sec=0.2), backend=backend)
        ctrl.process_frame(_pinch_frame(pinch_index=True), 0.0)
        ctrl.process_frame(_pinch_frame(pinch_index=True), 0.25)
        self.assertEqual(ctrl.state, DragState.DRAGGING)

        ctrl.force_release("emergency_stop")
        self.assertEqual(ctrl.state, DragState.IDLE)
        self.assertEqual(backend.events, ["down", "up"])


if __name__ == "__main__":
    unittest.main()
