"""Per-application context detection and context-aware gesture wheel bindings."""

from __future__ import annotations

import ctypes
import logging
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from src.gesture_os.virtual_keyboard import KeyboardBackend, create_default_keyboard_backend

logger = logging.getLogger(__name__)

MUSIC_PROCESS_NAMES = frozenset(
    {"spotify.exe", "vlc.exe", "musicbee.exe", "foobar2000.exe", "wmplayer.exe", "itunes.exe"}
)
BROWSER_PROCESS_NAMES = frozenset(
    {"chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe", "vivaldi.exe"}
)


@dataclass(frozen=True)
class ForegroundAppInfo:
    """Detected foreground application metadata."""

    process_name: str
    window_title: str
    category: str  # "music", "browser", "general", "unknown"


class ForegroundAppDetector:
    """Detects the foreground Windows process safely with graceful fallback."""

    def detect(self) -> ForegroundAppInfo:
        if sys.platform != "win32":
            return ForegroundAppInfo("unknown", "", "unknown")
        try:
            u32 = ctypes.windll.user32
            k32 = ctypes.windll.kernel32
            hwnd = u32.GetForegroundWindow()
            if not hwnd:
                return ForegroundAppInfo("unknown", "", "unknown")

            length = u32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(length + 1)
            u32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value

            pid = ctypes.c_ulong()
            u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            proc_name = "unknown"
            if pid.value:
                handle = k32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
                if handle:
                    try:
                        exe_buf = ctypes.create_unicode_buffer(512)
                        size = ctypes.c_ulong(512)
                        if k32.QueryFullProcessImageNameW(handle, 0, exe_buf, ctypes.byref(size)):
                            proc_name = exe_buf.value.rsplit("\\", 1)[-1].lower()
                    finally:
                        k32.CloseHandle(handle)

            category = self.categorize(proc_name, title)
            return ForegroundAppInfo(proc_name, title, category)
        except Exception as exc:
            logger.debug("Foreground app detection failed: %s", exc)
            return ForegroundAppInfo("unknown", "", "unknown")

    @staticmethod
    def categorize(process_name: str, window_title: str = "") -> str:
        proc = process_name.lower().strip()
        if proc in MUSIC_PROCESS_NAMES:
            return "music"
        if proc in BROWSER_PROCESS_NAMES:
            return "browser"
        if proc == "unknown" or not proc:
            return "unknown"
        return "general"


class PerAppContextController:
    """Routes context-specific wheel/gesture actions only to compatible foreground apps."""

    def __init__(
        self,
        detector: Optional[Callable[[], ForegroundAppInfo]] = None,
        keyboard_backend: Optional[KeyboardBackend] = None,
    ) -> None:
        self._detector = detector or ForegroundAppDetector().detect
        self._kb = keyboard_backend or create_default_keyboard_backend()
        self.last_detected: ForegroundAppInfo = ForegroundAppInfo("unknown", "", "unknown")

    def refresh(self) -> ForegroundAppInfo:
        try:
            self.last_detected = self._detector()
        except Exception:
            self.last_detected = ForegroundAppInfo("unknown", "", "unknown")
        return self.last_detected

    def get_context_actions(self) -> List[Dict[str, str]]:
        """Return compatible context actions for the active foreground category."""
        info = self.refresh()
        if info.category == "music":
            return [
                {"id": "ctx_play_pause", "label": "Play / Pause", "action": "media_play_pause"},
                {"id": "ctx_next_track", "label": "Next Track", "action": "media_next"},
                {"id": "ctx_prev_track", "label": "Previous Track", "action": "media_previous"},
                {"id": "ctx_vol_mute", "label": "Mute Volume", "action": "volume_mute"},
            ]
        if info.category == "browser":
            return [
                {"id": "ctx_next_tab", "label": "Next Tab", "action": "browser_next_tab"},
                {"id": "ctx_prev_tab", "label": "Previous Tab", "action": "browser_prev_tab"},
                {"id": "ctx_new_tab", "label": "New Tab", "action": "browser_new_tab"},
                {"id": "ctx_close_tab", "label": "Close Tab", "action": "browser_close_tab"},
            ]
        return []

    def execute_browser_action(self, action: str) -> Tuple[bool, str]:
        """Execute a browser tab shortcut ONLY when a browser is actually in focus."""
        info = self.refresh()
        if info.category != "browser":
            return False, f"Blocked '{action}': foreground app '{info.process_name}' is not a browser."
        if action == "browser_next_tab":
            self._kb.press_combo(("CTRL", "TAB"))
            return True, "Switched to next browser tab."
        if action == "browser_prev_tab":
            self._kb.press_combo(("CTRL", "SHIFT", "TAB"))
            return True, "Switched to previous browser tab."
        if action == "browser_new_tab":
            self._kb.press_combo(("CTRL", "T"))
            return True, "Opened new browser tab."
        if action == "browser_close_tab":
            self._kb.press_combo(("CTRL", "W"))
            return True, "Closed browser tab."
        return False, f"Unknown browser action '{action}'."

    def get_state(self) -> Dict[str, object]:
        info = self.refresh()
        return {
            "process_name": info.process_name,
            "window_title": info.window_title,
            "category": info.category,
            "context_actions": self.get_context_actions(),
        }
