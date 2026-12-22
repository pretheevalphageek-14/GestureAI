"""Unit tests for the Custom Action Assignment System."""

import tempfile
import unittest
from pathlib import Path

from src.custom_gestures import (
    ActionManager,
    ActionSecurityError,
    ActionType,
)
from src.recognition import GestureEvent
from tests.test_prediction_smoother import _hand_summary, _unified
from src.recognition import StabilizedGestureOutput


def _stabilized_event(gesture: str, target: str = "Left", ts: float = 1.0) -> StabilizedGestureOutput:
    raw = _unified(ts, left=_hand_summary(target, gesture, conf=0.9))
    return StabilizedGestureOutput(
        raw=raw,
        left_gesture=gesture if target == "Left" else None,
        left_confidence=0.9 if target == "Left" else 0.0,
        right_gesture=gesture if target == "Right" else None,
        right_confidence=0.9 if target == "Right" else 0.0,
        combined_gesture=gesture if target == "Combined" else "none",
        combined_confidence=0.9 if target == "Combined" else 0.0,
        events=(GestureEvent(target, gesture, "started", ts, 0.9),),
    )


class TestActionManager(unittest.TestCase):
    """Tests for action execution, cooldown, disable, and security validation."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.manager = ActionManager(
            db_path=str(self.root / "studio.db"),
            approved_sounds_dir=str(self.root / "sounds"),
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_callback_internal_event_and_cooldown(self) -> None:
        called = []
        self.manager.register_callback("greet", lambda args: called.append(args["msg"]))
        events_seen = []
        self.manager.register_event_listener(lambda name, p: events_seen.append(name))

        a1 = self.manager.assign_action(
            "Snap",
            ActionType.APP_CALLBACK,
            params={"callback_name": "greet", "args": {"msg": "hello"}},
            cooldown_sec=1.0,
        )
        self.manager.assign_action(
            "Snap",
            ActionType.INTERNAL_EVENT,
            params={"event_name": "snap_triggered"},
            cooldown_sec=1.0,
        )

        res1 = self.manager.process_output(_stabilized_event("Snap", ts=1.0))
        self.assertEqual(len(res1), 2)
        self.assertTrue(all(r.executed for r in res1))
        self.assertEqual(called, ["hello"])
        self.assertEqual(events_seen, ["snap_triggered"])

        # Within cooldown -> skipped
        res2 = self.manager.process_output(_stabilized_event("Snap", ts=1.2))
        self.assertTrue(all(not r.executed for r in res2))

        # Disable assignment -> not executed
        self.manager.set_enabled(a1.assignment_id, False)
        res3 = self.manager.process_output(_stabilized_event("Snap", ts=3.0))
        self.assertEqual(len(res3), 1)  # Only internal_event remains active

    def test_security_rejects_unapproved_paths_and_unregistered_callbacks(self) -> None:
        with self.assertRaises(ActionSecurityError):
            self.manager.assign_action(
                "BadSound",
                ActionType.PLAY_SOUND,
                params={"sound_path": "C:/Windows/System32/cmd.exe"},
            )

        a_cb = self.manager.assign_action(
            "Unregistered",
            ActionType.APP_CALLBACK,
            params={"callback_name": "not_in_allowlist"},
        )
        with self.assertRaises(ActionSecurityError):
            self.manager.preview_action(a_cb.assignment_id)

        a_auth = self.manager.assign_action(
            "Sensitive",
            ActionType.NOTIFICATION,
            params={"message": "ok"},
            requires_authorization=True,
            authorized=False,
        )
        res = self.manager.preview_action(a_auth.assignment_id)
        self.assertFalse(res.executed)


if __name__ == "__main__":
    unittest.main()
