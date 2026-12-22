"""Platform-aware display brightness controller with hardware capability detection."""

from __future__ import annotations

import logging
import math
import subprocess
import sys
from dataclasses import dataclass
from typing import Optional, Protocol

from src.gesture_os.os_core import GestureOSContext
from src.tracking.landmark_tracker import HandLandmarks, TrackedHandsFrame

logger = logging.getLogger(__name__)

_WRIST_ID = 0
_THUMB_TIP_ID = 4
_INDEX_TIP_ID = 8
_MIDDLE_MCP_ID = 9


class BrightnessBackend(Protocol):
    """Platform adapter for display brightness queries and updates."""

    def is_supported(self) -> bool:
        """Return True if hardware brightness control is supported."""

    def get_brightness(self) -> Optional[int]:
        """Return current brightness (0-100) or None if unsupported."""

    def set_brightness(self, level: int) -> bool:
        """Set brightness (0-100). Returns True if applied."""


class WindowsBrightnessBackend:
    """Windows WMI brightness backend for laptops/integrated displays."""

    def is_supported(self) -> bool:
        return self.get_brightness() is not None

    def get_brightness(self) -> Optional[int]:
        if sys.platform != "win32":
            return None
        try:
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness).CurrentBrightness",
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip().isdigit():
                return max(0, min(100, int(proc.stdout.strip())))
        except Exception as exc:
            logger.debug("Brightness query unsupported: %s", exc)
        return None

    def set_brightness(self, level: int) -> bool:
        if sys.platform != "win32":
            return False
        clamped = max(0, min(100, int(level)))
        try:
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    f"(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods).WmiSetBrightness(1, {clamped})",
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            return proc.returncode == 0
        except Exception as exc:
            logger.warning("Brightness update failed gracefully: %s", exc)
            return False


class NullBrightnessBackend:
    """Fallback backend when brightness hardware control is unavailable."""

    def is_supported(self) -> bool:
        return False

    def get_brightness(self) -> Optional[int]:
        return None

    def set_brightness(self, level: int) -> bool:
        return False


def create_default_brightness_backend() -> BrightnessBackend:
    """Select the appropriate BrightnessBackend for the current platform."""
    if sys.platform == "win32":
        return WindowsBrightnessBackend()
    return NullBrightnessBackend()


@dataclass(frozen=True)
class BrightnessConfig:
    """Configuration for step and continuous brightness adjustment."""

    active_hand: str = "Left"
    step_size: int = 10
    min_pinch_ratio: float = 0.20
    max_pinch_ratio: float = 1.10
    change_deadzone: int = 5


class BrightnessController:
    """Controls display brightness with capability detection and safe fallbacks."""

    def __init__(
        self,
        config: Optional[BrightnessConfig] = None,
        backend: Optional[BrightnessBackend] = None,
    ) -> None:
        """Initialize BrightnessController and detect hardware support."""
        self.config = config or BrightnessConfig()
        self.backend: BrightnessBackend = backend or create_default_brightness_backend()
        self._last_pct: Optional[int] = None

    def is_supported(self) -> bool:
        """Return True if brightness control is supported on this hardware."""
        return self.backend.is_supported()

    def increase(self, step: Optional[int] = None) -> Optional[int]:
        """Increase brightness by step%. Returns new level or None if unsupported."""
        current = self.backend.get_brightness()
        if current is None:
            return None
        delta = self.config.step_size if step is None else step
        target = max(0, min(100, current + delta))
        return target if self.backend.set_brightness(target) else None

    def decrease(self, step: Optional[int] = None) -> Optional[int]:
        """Decrease brightness by step%. Returns new level or None if unsupported."""
        current = self.backend.get_brightness()
        if current is None:
            return None
        delta = self.config.step_size if step is None else step
        target = max(0, min(100, current - delta))
        return target if self.backend.set_brightness(target) else None

    def update_continuous_from_frame(
        self, tracked_frame: TrackedHandsFrame
    ) -> Optional[int]:
        """Map thumb-index spread to 0-100% brightness when supported."""
        if not self.backend.is_supported():
            return None

        hand: Optional[HandLandmarks] = (
            tracked_frame.left_hand
            if self.config.active_hand == "Left"
            else tracked_frame.right_hand
        )
        if hand is None:
            self._last_pct = None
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
        target = int(round(norm * 100.0))

        if (
            self._last_pct is None
            or abs(target - self._last_pct) >= self.config.change_deadzone
        ):
            if self.backend.set_brightness(target):
                self._last_pct = target
        return target

    def handle_brightness_up(self, _ctx: GestureOSContext) -> str:
        lvl = self.increase()
        return f"brightness={lvl}%" if lvl is not None else "Brightness unsupported."

    def handle_brightness_down(self, _ctx: GestureOSContext) -> str:
        lvl = self.decrease()
        return f"brightness={lvl}%" if lvl is not None else "Brightness unsupported."

    def handle_continuous(self, ctx: GestureOSContext) -> str:
        if ctx.tracked_frame is None:
            return "No frame."
        lvl = self.update_continuous_from_frame(ctx.tracked_frame)
        return f"brightness={lvl}%" if lvl is not None else "Brightness unsupported or hand missing."
