"""Unit tests for the Safety and Permissions module."""

import unittest

from src.gesture_os import (
    DragConfig,
    DragController,
    DragState,
    GestureOSDispatcher,
    NullDragBackend,
    PermissionTier,
    SafetyConfig,
    SafetyGuard,
    SafetyViolationError,
)
from tests.test_click_controller import _pinch_frame


class TestSafetyGuard(unittest.TestCase):
    """Tests for permission tiers, confirmation, rate limits, and emergency stop."""

    def test_permission_tiers_confirmation_and_rate_limit(self) -> None:
        disp = GestureOSDispatcher()
        guard = SafetyGuard(
            disp, SafetyConfig(max_actions_per_second=2, min_gesture_confidence=0.7)
        )
        guard.set_action_tier("launch_app", PermissionTier.RESTRICTED)

        # Restricted tier not granted yet
        ok, _ = guard.authorize_and_record("launch_app", 0.9, 1.0)
        self.assertFalse(ok)

        # Grant tier, still needs explicit confirmation
        guard.grant_tier(PermissionTier.RESTRICTED)
        ok, _ = guard.authorize_and_record("launch_app", 0.9, 1.1)
        self.assertFalse(ok)

        guard.confirm_action("launch_app")
        ok, _ = guard.authorize_and_record("launch_app", 0.9, 1.2)
        self.assertTrue(ok)

        # Rate limit (max 2/sec): 2nd succeeds, 3rd blocked
        ok2, _ = guard.authorize_and_record("cursor_move", 0.9, 1.3)
        ok3, _ = guard.authorize_and_record("cursor_move", 0.9, 1.4)
        self.assertTrue(ok2)
        self.assertFalse(ok3)

    def test_emergency_stop_releases_drag_and_label_sanitization(self) -> None:
        disp = GestureOSDispatcher()
        drag = DragController(DragConfig(hold_duration_sec=0.1), backend=NullDragBackend())
        guard = SafetyGuard(disp, drag_controller=drag)
        guard.master_enable()

        drag.process_frame(_pinch_frame(pinch_index=True), 0.0)
        drag.process_frame(_pinch_frame(pinch_index=True), 0.2)
        self.assertEqual(drag.state, DragState.DRAGGING)

        guard.trigger_emergency_stop("safety_test")
        self.assertEqual(drag.state, DragState.IDLE)

        with self.assertRaises(SafetyViolationError):
            guard.validate_no_code_execution("snap && rm -rf /")


if __name__ == "__main__":
    unittest.main()
