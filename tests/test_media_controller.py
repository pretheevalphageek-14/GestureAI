"""Unit tests for the Media Controls module."""

import unittest
from typing import List

from src.gesture_os import GestureOSDispatcher, MediaController
from tests.test_gesture_os_core import _stab


class _MockMediaBackend:
    def __init__(self) -> None:
        self.events: List[str] = []

    def play_pause(self) -> None:
        self.events.append("play_pause")

    def next_track(self) -> None:
        self.events.append("next")

    def previous_track(self) -> None:
        self.events.append("prev")

    def mute(self) -> None:
        self.events.append("mute")


class TestMediaController(unittest.TestCase):
    """Tests for media controls and configurable gesture assignments."""

    def test_media_controls_via_dispatcher(self) -> None:
        backend = _MockMediaBackend()
        ctrl = MediaController(backend=backend)
        disp = GestureOSDispatcher()
        disp.enable()
        ctrl.register_with_dispatcher(disp, cooldown_sec=0.0)

        disp.process(_stab("stop_gesture", ts=1.0, started=(("Left", "stop_gesture"),)))
        disp.process(_stab("swipe_right", ts=2.0, started=(("Right", "swipe_right"),)))
        disp.process(_stab("swipe_left", ts=3.0, started=(("Right", "swipe_left"),)))
        disp.process(_stab("closed_fist", ts=4.0, started=(("Left", "closed_fist"),)))

        self.assertEqual(backend.events, ["play_pause", "next", "prev", "mute"])


if __name__ == "__main__":
    unittest.main()
