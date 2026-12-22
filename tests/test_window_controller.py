"""Unit tests for the Application and Window Control module."""

import tempfile
import unittest
from pathlib import Path
from typing import List
from unittest.mock import patch

from src.gesture_os import (
    GestureOSDispatcher,
    WindowController,
    WindowSecurityError,
)
from tests.test_gesture_os_core import _stab


class _MockWindowBackend:
    def __init__(self) -> None:
        self.calls: List[str] = []

    def minimize_active(self) -> bool:
        self.calls.append("minimize")
        return True

    def maximize_active(self) -> bool:
        self.calls.append("maximize")
        return True

    def restore_active(self) -> bool:
        self.calls.append("restore")
        return True

    def switch_application(self) -> None:
        self.calls.append("switch_app")

    def switch_window(self) -> None:
        self.calls.append("switch_window")

    def snap_left(self) -> None:
        self.calls.append("snap_left")

    def snap_right(self) -> None:
        self.calls.append("snap_right")


class TestWindowController(unittest.TestCase):
    """Tests for window management actions and authorized app launching."""

    def test_window_actions_via_dispatcher(self) -> None:
        backend = _MockWindowBackend()
        ctrl = WindowController(backend=backend)
        disp = GestureOSDispatcher()
        disp.enable()
        disp.registry.register("win_min", ctrl.handle_minimize)
        disp.registry.register("win_max", ctrl.handle_maximize)
        disp.registry.register("win_app", ctrl.handle_switch_app)
        disp.add_mapping("thumbs_down", "win_min", cooldown_sec=0.0, debounce_sec=0.0)
        disp.add_mapping("thumbs_up", "win_max", cooldown_sec=0.0, debounce_sec=0.0)
        disp.add_mapping("swipe_right", "win_app", cooldown_sec=0.0, debounce_sec=0.0)

        disp.process(_stab("thumbs_down", ts=1.0, started=(("Left", "thumbs_down"),)))
        disp.process(_stab("thumbs_up", ts=2.0, started=(("Left", "thumbs_up"),)))
        disp.process(_stab("swipe_right", ts=3.0, started=(("Right", "swipe_right"),)))

        self.assertEqual(backend.calls, ["minimize", "maximize", "switch_app"])

    def test_app_launch_requires_explicit_authorization(self) -> None:
        ctrl = WindowController(backend=_MockWindowBackend())
        with self.assertRaises(WindowSecurityError):
            ctrl.launch_app("unconfigured")

        with tempfile.TemporaryDirectory() as tmp:
            fake_exe = Path(tmp) / "app.exe"
            fake_exe.write_bytes(b"MZ")

            ctrl.authorize_app("denied_app", str(fake_exe), authorized=False)
            with self.assertRaises(WindowSecurityError):
                ctrl.launch_app("denied_app")

            ctrl.authorize_app("allowed_app", str(fake_exe), authorized=True)
            with patch("src.gesture_os.window_controller.subprocess.Popen") as mock_p:
                msg = ctrl.launch_app("allowed_app")
                self.assertIn("allowed_app", msg)
                mock_p.assert_called_once_with([str(fake_exe.resolve())], shell=False)


if __name__ == "__main__":
    unittest.main()
