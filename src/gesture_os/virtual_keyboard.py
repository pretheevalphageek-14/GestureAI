"""Gesture-driven virtual keyboard with key selection, modifiers, and anti-repeat."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Set, Tuple

from src.gesture_os.os_core import GestureOSContext

_SPECIAL_VK: Dict[str, int] = {
    "BACKSPACE": 0x08,
    "TAB": 0x09,
    "ENTER": 0x0D,
    "SHIFT": 0x10,
    "CTRL": 0x11,
    "ALT": 0x12,
    "ESC": 0x1B,
    "SPACE": 0x20,
    "LEFT": 0x25,
    "UP": 0x26,
    "RIGHT": 0x27,
    "DOWN": 0x28,
    "WIN": 0x5B,
}

DEFAULT_KEY_ROWS: Tuple[Tuple[str, ...], ...] = (
    ("Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"),
    ("A", "S", "D", "F", "G", "H", "J", "K", "L", "BACKSPACE"),
    ("SHIFT", "Z", "X", "C", "V", "B", "N", "M", "ENTER"),
    ("CTRL", "ALT", "SPACE"),
)


class KeyboardBackend(Protocol):
    """Platform adapter for OS keyboard input."""

    def tap_key(self, key: str, modifiers: Tuple[str, ...] = ()) -> None:
        """Tap a key with optional modifier keys held."""

    def press_combo(self, keys: Tuple[str, ...]) -> None:
        """Press and release a multi-key shortcut combination."""


class WindowsKeyboardBackend:
    """Native Windows keyboard backend via user32.keybd_event."""

    _KEYUP = 0x0002

    def _vk_for(self, key: str) -> Optional[int]:
        upper = key.upper()
        if upper in _SPECIAL_VK:
            return _SPECIAL_VK[upper]
        if len(key) == 1:
            vk = ctypes.windll.user32.VkKeyScanW(ord(key))
            if vk != -1:
                return vk & 0xFF
        return None

    def tap_key(self, key: str, modifiers: Tuple[str, ...] = ()) -> None:
        u32 = ctypes.windll.user32
        mod_vks = [vk for m in modifiers if (vk := self._vk_for(m)) is not None]
        key_vk = self._vk_for(key)
        if key_vk is None:
            return

        for vk in mod_vks:
            u32.keybd_event(vk, 0, 0, 0)
        u32.keybd_event(key_vk, 0, 0, 0)
        u32.keybd_event(key_vk, 0, self._KEYUP, 0)
        for vk in reversed(mod_vks):
            u32.keybd_event(vk, 0, self._KEYUP, 0)

    def press_combo(self, keys: Tuple[str, ...]) -> None:
        if not keys:
            return
        self.tap_key(keys[-1], modifiers=keys[:-1])


class NullKeyboardBackend:
    """Safe no-op fallback for unsupported or headless environments."""

    def tap_key(self, key: str, modifiers: Tuple[str, ...] = ()) -> None:
        return None

    def press_combo(self, keys: Tuple[str, ...]) -> None:
        return None


def create_default_keyboard_backend() -> KeyboardBackend:
    if sys.platform == "win32":
        return WindowsKeyboardBackend()
    return NullKeyboardBackend()


@dataclass(frozen=True)
class VirtualKeyboardConfig:
    """Configuration for virtual keyboard region, dwell, and anti-repeat."""

    x_min: float = 0.10
    x_max: float = 0.90
    y_min: float = 0.45
    y_max: float = 0.92
    key_cooldown_sec: float = 0.35
    dwell_confirm_sec: float = 0.65


class VirtualKeyboard:
    """On-screen virtual keyboard with hover selection, modifiers, and anti-repeat."""

    def __init__(
        self,
        config: Optional[VirtualKeyboardConfig] = None,
        backend: Optional[KeyboardBackend] = None,
        rows: Tuple[Tuple[str, ...], ...] = DEFAULT_KEY_ROWS,
    ) -> None:
        self.config = config or VirtualKeyboardConfig()
        self.backend: KeyboardBackend = backend or create_default_keyboard_backend()
        self.rows = rows

        self.is_open: bool = False
        self.hovered_key: Optional[str] = None
        self.active_modifiers: Set[str] = set()
        self.typed_history: List[str] = []

        self._hover_start_ts: Optional[float] = None
        self._last_key_ts: float = -1e9

    def open(self) -> None:
        self.is_open = True

    def close(self) -> None:
        self.is_open = False
        self.hovered_key = None
        self._hover_start_ts = None

    def select_key_at(self, norm_x: float, norm_y: float) -> Optional[str]:
        """Map normalized (x, y) to the key under the cursor."""
        cfg = self.config
        if not (cfg.x_min <= norm_x <= cfg.x_max and cfg.y_min <= norm_y <= cfg.y_max):
            self.hovered_key = None
            return None

        rel_y = (norm_y - cfg.y_min) / (cfg.y_max - cfg.y_min)
        row_idx = min(len(self.rows) - 1, max(0, int(rel_y * len(self.rows))))
        row = self.rows[row_idx]

        rel_x = (norm_x - cfg.x_min) / (cfg.x_max - cfg.x_min)
        col_idx = min(len(row) - 1, max(0, int(rel_x * len(row))))
        self.hovered_key = row[col_idx]
        return self.hovered_key

    def confirm_key(
        self, key: str, timestamp: float
    ) -> Optional[str]:
        """Confirm and type a key, honoring cooldown and modifier toggles."""
        if (timestamp - self._last_key_ts) < self.config.key_cooldown_sec:
            return None

        upper = key.upper()
        self._last_key_ts = timestamp

        if upper in ("SHIFT", "CTRL", "ALT"):
            if upper in self.active_modifiers:
                self.active_modifiers.remove(upper)
            else:
                self.active_modifiers.add(upper)
            return f"MOD:{upper}"

        mods = tuple(sorted(self.active_modifiers))
        self.backend.tap_key(upper if upper in _SPECIAL_VK else key.lower(), modifiers=mods)
        self.active_modifiers.clear()
        self.typed_history.append(upper)
        return upper

    def process_hover_and_confirm(
        self,
        norm_x: float,
        norm_y: float,
        confirm_pinch: bool,
        timestamp: float,
    ) -> Optional[str]:
        """Update hovered key and type on pinch confirmation or dwell timeout."""
        if not self.is_open:
            return None

        prev_key = self.hovered_key
        key = self.select_key_at(norm_x, norm_y)
        if key is None:
            self._hover_start_ts = None
            return None

        if key != prev_key:
            self._hover_start_ts = timestamp

        if confirm_pinch:
            self._hover_start_ts = None
            return self.confirm_key(key, timestamp)

        if (
            self._hover_start_ts is not None
            and (timestamp - self._hover_start_ts) >= self.config.dwell_confirm_sec
        ):
            self._hover_start_ts = timestamp
            return self.confirm_key(key, timestamp)

        return None

    def handle_special_key(self, ctx: GestureOSContext) -> str:
        """GestureOSDispatcher handler for direct Space/Enter/Backspace bindings."""
        key = str(ctx.params.get("key", "SPACE")).upper()
        typed = self.confirm_key(key, ctx.timestamp)
        return f"Typed {typed}" if typed else "Cooldown active."
