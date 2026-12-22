"""Application switching, window management, and authorized app launching."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Protocol

from src.gesture_os.os_core import GestureOSContext
from src.gesture_os.virtual_keyboard import (
    KeyboardBackend,
    create_default_keyboard_backend,
)


class WindowSecurityError(Exception):
    """Raised when an unauthorized or unconfigured application launch is attempted."""


class WindowBackend(Protocol):
    """Platform adapter for foreground window state and switching."""

    def minimize_active(self) -> bool:
        """Minimize the currently active window."""

    def maximize_active(self) -> bool:
        """Maximize the currently active window."""

    def restore_active(self) -> bool:
        """Restore the currently active window."""

    def switch_application(self) -> None:
        """Switch to the next application (e.g., Alt+Tab)."""

    def switch_window(self) -> None:
        """Cycle windows / task view."""

    def snap_left(self) -> None:
        """Snap active window to the left half of the screen."""

    def snap_right(self) -> None:
        """Snap active window to the right half of the screen."""


class WindowsWindowBackend:
    """Native Windows window management via user32 + keyboard shortcuts."""

    _SW_MAXIMIZE = 3
    _SW_MINIMIZE = 6
    _SW_RESTORE = 9

    def __init__(self, keyboard_backend: Optional[KeyboardBackend] = None) -> None:
        self.kb = keyboard_backend or create_default_keyboard_backend()

    def _show_foreground(self, cmd: int) -> bool:
        u32 = ctypes.windll.user32
        hwnd = u32.GetForegroundWindow()
        if not hwnd:
            return False
        return bool(u32.ShowWindow(hwnd, cmd))

    def minimize_active(self) -> bool:
        return self._show_foreground(self._SW_MINIMIZE)

    def maximize_active(self) -> bool:
        return self._show_foreground(self._SW_MAXIMIZE)

    def restore_active(self) -> bool:
        return self._show_foreground(self._SW_RESTORE)

    def switch_application(self) -> None:
        self.kb.press_combo(("ALT", "TAB"))

    def switch_window(self) -> None:
        self.kb.press_combo(("ALT", "ESC"))

    def snap_left(self) -> None:
        self.kb.press_combo(("WIN", "LEFT"))

    def snap_right(self) -> None:
        self.kb.press_combo(("WIN", "RIGHT"))


class NullWindowBackend:
    """Safe no-op fallback for unsupported or headless environments."""

    def minimize_active(self) -> bool:
        return False

    def maximize_active(self) -> bool:
        return False

    def restore_active(self) -> bool:
        return False

    def switch_application(self) -> None:
        return None

    def switch_window(self) -> None:
        return None

    def snap_left(self) -> None:
        return None

    def snap_right(self) -> None:
        return None


def create_default_window_backend() -> WindowBackend:
    if sys.platform == "win32":
        return WindowsWindowBackend()
    return NullWindowBackend()


@dataclass(frozen=True)
class AuthorizedAppEntry:
    """Explicitly configured and authorized application launch entry."""

    app_id: str
    executable_path: Path
    authorized: bool = True


class WindowController:
    """Manages window controls and strictly allowlisted application launches."""

    def __init__(self, backend: Optional[WindowBackend] = None) -> None:
        """Initialize WindowController with platform backend and empty app allowlist."""
        self.backend: WindowBackend = backend or create_default_window_backend()
        self._authorized_apps: Dict[str, AuthorizedAppEntry] = {}

    def authorize_app(
        self, app_id: str, executable_path: str, authorized: bool = True
    ) -> AuthorizedAppEntry:
        """Explicitly register an application executable in the launch allowlist."""
        clean_id = app_id.strip()
        if not clean_id:
            raise ValueError("app_id cannot be empty.")
        exe = Path(executable_path).resolve()
        if not exe.exists() or not exe.is_file():
            raise WindowSecurityError(f"Executable does not exist: {exe}")

        entry = AuthorizedAppEntry(
            app_id=clean_id, executable_path=exe, authorized=authorized
        )
        self._authorized_apps[clean_id] = entry
        return entry

    def launch_app(self, app_id: str) -> str:
        """Launch an explicitly authorized application without shell expansion."""
        if app_id not in self._authorized_apps:
            raise WindowSecurityError(
                f"Application '{app_id}' is not configured in the allowlist."
            )
        entry = self._authorized_apps[app_id]
        if not entry.authorized:
            raise WindowSecurityError(
                f"Application '{app_id}' is not authorized to launch."
            )
        subprocess.Popen([str(entry.executable_path)], shell=False)
        return f"Launched '{app_id}'"

    def handle_minimize(self, _ctx: GestureOSContext) -> str:
        return "minimized" if self.backend.minimize_active() else "minimize_unavailable"

    def handle_maximize(self, _ctx: GestureOSContext) -> str:
        return "maximized" if self.backend.maximize_active() else "maximize_unavailable"

    def handle_restore(self, _ctx: GestureOSContext) -> str:
        return "restored" if self.backend.restore_active() else "restore_unavailable"

    def handle_switch_app(self, _ctx: GestureOSContext) -> str:
        self.backend.switch_application()
        return "switched_app"

    def handle_switch_window(self, _ctx: GestureOSContext) -> str:
        self.backend.switch_window()
        return "switched_window"

    def handle_snap_left(self, _ctx: GestureOSContext) -> str:
        self.backend.snap_left()
        return "snapped_left"

    def handle_snap_right(self, _ctx: GestureOSContext) -> str:
        self.backend.snap_right()
        return "snapped_right"

    def handle_launch_app(self, ctx: GestureOSContext) -> str:
        app_id = str(ctx.params.get("app_id", ""))
        return self.launch_app(app_id)
