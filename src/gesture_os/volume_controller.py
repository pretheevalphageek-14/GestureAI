"""Platform-safe system volume controller (step, mute, and continuous pinch)."""

from __future__ import annotations

import ctypes
import math
import sys
from dataclasses import dataclass
from typing import Optional, Protocol

from src.gesture_os.os_core import GestureOSContext
from src.tracking.landmark_tracker import HandLandmarks, TrackedHandsFrame

_WRIST_ID = 0
_THUMB_TIP_ID = 4
_INDEX_TIP_ID = 8
_MIDDLE_MCP_ID = 9


class VolumeBackend(Protocol):
    """Platform adapter for system audio volume control."""

    def volume_up(self, steps: int = 1) -> None:
        """Increase system volume by N steps."""

    def volume_down(self, steps: int = 1) -> None:
        """Decrease system volume by N steps."""

    def toggle_mute(self) -> None:
        """Toggle system audio mute state."""


class WindowsVolumeBackend:
    """Native Windows volume backend using user32.keybd_event media keys."""

    _VK_VOLUME_MUTE = 0xAD
    _VK_VOLUME_DOWN = 0xAE
    _VK_VOLUME_UP = 0xAF
    _KEYEVENTF_KEYUP = 0x0002

    def _tap_key(self, vk_code: int) -> None:
        u32 = ctypes.windll.user32
        u32.keybd_event(vk_code, 0, 0, 0)
        u32.keybd_event(vk_code, 0, self._KEYEVENTF_KEYUP, 0)

    def volume_up(self, steps: int = 1) -> None:
        for _ in range(max(1, steps)):
            self._tap_key(self._VK_VOLUME_UP)

    def volume_down(self, steps: int = 1) -> None:
        for _ in range(max(1, steps)):
            self._tap_key(self._VK_VOLUME_DOWN)

    def toggle_mute(self) -> None:
        self._tap_key(self._VK_VOLUME_MUTE)


class NullVolumeBackend:
    """Safe no-op fallback for unsupported or headless environments."""

    def volume_up(self, steps: int = 1) -> None:
        return None

    def volume_down(self, steps: int = 1) -> None:
        return None

    def toggle_mute(self) -> None:
        return None


def create_default_volume_backend() -> VolumeBackend:
    """Select the appropriate VolumeBackend for the current platform."""
    if sys.platform == "win32":
        return WindowsVolumeBackend()
    return NullVolumeBackend()


@dataclass(frozen=True)
class VolumeConfig:
    """Configuration for discrete and continuous volume gestures."""

    active_hand: str = "Left"
    min_pinch_ratio: float = 0.20
    max_pinch_ratio: float = 1.10
    step_deadzone: int = 4  # Minimum % delta before emitting volume step
    total_steps: int = 50   # Windows media key granularity (~2% per step)


class VolumeController:
    """Controls system volume via discrete gestures or continuous pinch distance."""

    def __init__(
        self,
        config: Optional[VolumeConfig] = None,
        backend: Optional[VolumeBackend] = None,
    ) -> None:
        """Initialize VolumeController with thresholds and platform backend."""
        self.config = config or VolumeConfig()
        self.backend: VolumeBackend = backend or create_default_volume_backend()
        self._last_level_pct: Optional[int] = None

    def volume_up(self, steps: int = 1) -> None:
        self.backend.volume_up(steps)

    def volume_down(self, steps: int = 1) -> None:
        self.backend.volume_down(steps)

    def toggle_mute(self) -> None:
        self.backend.toggle_mute()

    def reset_continuous(self) -> None:
        """Reset continuous pinch tracking anchor."""
        self._last_level_pct = None

    def update_continuous_from_frame(
        self, tracked_frame: TrackedHandsFrame
    ) -> Optional[int]:
        """Map thumb-index distance to 0-100% and emit incremental volume steps."""
        hand: Optional[HandLandmarks] = (
            tracked_frame.left_hand
            if self.config.active_hand == "Left"
            else tracked_frame.right_hand
        )
        if hand is None:
            self.reset_continuous()
            return None

        lms = hand.landmarks
        palm_scale = max(
            math.hypot(
                lms[_MIDDLE_MCP_ID].x - lms[_WRIST_ID].x,
                lms[_MIDDLE_MCP_ID].y - lms[_WRIST_ID].y,
            ),
            1e-6,
        )
        ratio = (
            math.hypot(
                lms[_THUMB_TIP_ID].x - lms[_INDEX_TIP_ID].x,
                lms[_THUMB_TIP_ID].y - lms[_INDEX_TIP_ID].y,
            )
            / palm_scale
        )
        span = max(self.config.max_pinch_ratio - self.config.min_pinch_ratio, 1e-6)
        norm = max(0.0, min(1.0, (ratio - self.config.min_pinch_ratio) / span))
        target_pct = int(round(norm * 100.0))

        if self._last_level_pct is None:
            self._last_level_pct = target_pct
            return target_pct

        diff = target_pct - self._last_level_pct
        if abs(diff) >= self.config.step_deadzone:
            steps = max(1, int(round(abs(diff) / (100.0 / self.config.total_steps))))
            if diff > 0:
                self.backend.volume_up(steps)
            else:
                self.backend.volume_down(steps)
            self._last_level_pct = target_pct

        return target_pct

    def handle_volume_up(self, ctx: GestureOSContext) -> str:
        steps = int(ctx.params.get("steps", 1))
        self.volume_up(steps)
        return f"volume_up({steps})"

    def handle_volume_down(self, ctx: GestureOSContext) -> str:
        steps = int(ctx.params.get("steps", 1))
        self.volume_down(steps)
        return f"volume_down({steps})"

    def handle_mute(self, _ctx: GestureOSContext) -> str:
        self.toggle_mute()
        return "volume_mute_toggled"

    def handle_continuous(self, ctx: GestureOSContext) -> str:
        if ctx.tracked_frame is None:
            return "No frame."
        lvl = self.update_continuous_from_frame(ctx.tracked_frame)
        return f"volume_target={lvl}%" if lvl is not None else "Hand not visible."
