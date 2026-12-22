"""Unit tests for the Two-Hand Advanced Shortcuts module."""

import unittest
from typing import List

from src.gesture_os import (
    GestureOSDispatcher,
    ShortcutConflictError,
    TwoHandShortcutManager,
)
from tests.test_gesture_os_core import _stab


class TestTwoHandShortcuts(unittest.TestCase):
    """Tests for symmetric, asymmetric, conflict prevention, and confirmation."""

    def test_symmetric_asymmetric_confirmation_and_conflict(self) -> None:
        disp = GestureOSDispatcher()
        disp.enable()
        fired: List[str] = []
        disp.registry.register("zoom_in", lambda _c: fired.append("zoom_in") or "ok")
        disp.registry.register("task_view", lambda _c: fired.append("task_view") or "ok")

        mgr = TwoHandShortcutManager(disp)
        sc_sym = mgr.register_shortcut(
            "task_view", combined_gesture="both_peace_signs", confirm_frames=2
        )
        sc_asym = mgr.register_shortcut(
            "zoom_in",
            left_gesture="open_palm",
            right_gesture="closed_fist",
            confirm_frames=2,
        )
        self.assertTrue(sc_sym.is_symmetric)
        self.assertFalse(sc_asym.is_symmetric)

        # Duplicate signature rejected
        with self.assertRaises(ShortcutConflictError):
            mgr.register_shortcut("zoom_in", combined_gesture="both_peace_signs")

        # Frame 1 -> confirmation pending
        self.assertEqual(
            mgr.process(_stab("peace_sign", "peace_sign", "both_peace_signs", ts=1.0)),
            [],
        )
        # Frame 2 -> confirmed & executed
        res = mgr.process(_stab("peace_sign", "peace_sign", "both_peace_signs", ts=1.05))
        self.assertEqual(len(res), 1)
        self.assertEqual(fired, ["task_view"])

        # Asymmetric shortcut
        mgr.process(_stab("open_palm", "closed_fist", "left_open_right_closed", ts=2.0))
        mgr.process(_stab("open_palm", "closed_fist", "left_open_right_closed", ts=2.05))
        self.assertEqual(fired, ["task_view", "zoom_in"])


if __name__ == "__main__":
    unittest.main()
