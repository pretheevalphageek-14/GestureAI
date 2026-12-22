"""System media playback controller (play/pause, next, previous, mute)."""

from __future__ import annotations

import ctypes
import sys
from typing import Dict, Optional, Protocol

from src.gesture_os.os_core import GestureOSContext, GestureOSDispatcher


class MediaBackend(Protocol):
    """Platform adapter for media transport keys."""

    def play_pause(self) -> None:
        """Toggle media play/pause."""

    def next_track(self) -> None:
        """Skip to next track."""

    def previous_track(self) -> None:
        """Return to previous track."""

    def mute(self) -> None:
        """Toggle mute."""


class WindowsMediaBackend:
    """Native Windows media key backend via user32.keybd_event."""

    _VK_VOLUME_MUTE = 0xAD
    _VK_MEDIA_NEXT = 0xB0
    _VK_MEDIA_PREV = 0xB1
    _VK_MEDIA_PLAY_PAUSE = 0xB3
    _KEYUP = 0x0002

    def _tap(self, vk: int) -> None:
        u32 = ctypes.windll.user32
        u32.keybd_event(vk, 0, 0, 0)
        u32.keybd_event(vk, 0, self._KEYUP, 0)

    def play_pause(self) -> None:
        self._tap(self._VK_MEDIA_PLAY_PAUSE)

    def next_track(self) -> None:
        self._tap(self._VK_MEDIA_NEXT)

    def previous_track(self) -> None:
        self._tap(self._VK_MEDIA_PREV)

    def mute(self) -> None:
        self._tap(self._VK_VOLUME_MUTE)


class NullMediaBackend:
    """Safe no-op fallback for unsupported or headless environments."""

    def play_pause(self) -> None:
        return None

    def next_track(self) -> None:
        return None

    def previous_track(self) -> None:
        return None

    def mute(self) -> None:
        return None


def create_default_media_backend() -> MediaBackend:
    if sys.platform == "win32":
        return WindowsMediaBackend()
    return NullMediaBackend()


DEFAULT_MEDIA_GESTURES: Dict[str, str] = {
    "play_pause": "stop_gesture",
    "next_track": "swipe_right",
    "previous_track": "swipe_left",
    "media_mute": "closed_fist",
}


class MediaController:
    """Dispatches gesture commands to OS media playback controls."""

    def __init__(self, backend: Optional[MediaBackend] = None) -> None:
        """Initialize MediaController with platform backend."""
        self.backend: MediaBackend = backend or create_default_media_backend()

    def register_with_dispatcher(
        self,
        dispatcher: GestureOSDispatcher,
        gesture_assignments: Optional[Dict[str, str]] = None,
        cooldown_sec: float = 0.6,
    ) -> None:
        """Register media actions and configurable gesture mappings."""
        dispatcher.registry.register("media_play_pause", self.handle_play_pause)
        dispatcher.registry.register("media_next", self.handle_next_track)
        dispatcher.registry.register("media_previous", self.handle_previous_track)
        dispatcher.registry.register("media_mute", self.handle_mute)

        mapping_cfg = gesture_assignments or DEFAULT_MEDIA_GESTURES
        action_map = {
            "play_pause": "media_play_pause",
            "next_track": "media_next",
            "previous_track": "media_previous",
            "media_mute": "media_mute",
        }
        for key, action_name in action_map.items():
            gesture = mapping_cfg.get(key)
            if gesture:
                dispatcher.add_mapping(
                    gesture,
                    action_name,
                    trigger_on="started",
                    cooldown_sec=cooldown_sec,
                )

    def handle_play_pause(self, _ctx: GestureOSContext) -> str:
        self.backend.play_pause()
        return "media_play_pause"

    def handle_next_track(self, _ctx: GestureOSContext) -> str:
        self.backend.next_track()
        return "media_next"

    def handle_previous_track(self, _ctx: GestureOSContext) -> str:
        self.backend.previous_track()
        return "media_previous"

    def handle_mute(self, _ctx: GestureOSContext) -> str:
        self.backend.mute()
        return "media_mute"
