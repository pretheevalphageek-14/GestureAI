"""Virtual mouse controller with calibration, smoothing, acceleration, and OS adapter."""

from __future__ import annotations

import ctypes
import math
import sys
from dataclasses import dataclass
from typing import Optional, Protocol, Tuple

from src.gesture_os.os_core import GestureOSContext
from src.tracking.landmark_tracker import HandLandmarks, TrackedHandsFrame

_INDEX_TIP_ID = 8


class MouseBackend(Protocol):
    """Platform adapter interface for cursor positioning."""

    def get_screen_size(self) -> Tuple[int, int]:
        """Return (width, height) of the primary display in pixels."""

    def move_cursor(self, x: int, y: int) -> None:
        """Move the OS cursor to absolute pixel coordinates (x, y)."""


class WindowsMouseBackend:
    """Native Windows cursor backend using user32.dll (zero extra dependencies)."""

    def get_screen_size(self) -> Tuple[int, int]:
        user32 = ctypes.windll.user32
        return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))

    def move_cursor(self, x: int, y: int) -> None:
        ctypes.windll.user32.SetCursorPos(int(x), int(y))


class NullMouseBackend:
    """Safe no-op fallback for unsupported or headless environments."""

    def __init__(self, width: int = 1920, height: int = 1080) -> None:
        self._size = (width, height)

    def get_screen_size(self) -> Tuple[int, int]:
        return self._size

    def move_cursor(self, x: int, y: int) -> None:
        return None


def create_default_mouse_backend() -> MouseBackend:
    """Select the appropriate MouseBackend for the current platform."""
    if sys.platform == "win32":
        return WindowsMouseBackend()
    return NullMouseBackend()


@dataclass(frozen=True)
class VirtualMouseConfig:
    """Configuration for index-finger cursor mapping, smoothing, and acceleration."""

    active_hand: str = "Right"  # "Left" or "Right"
    x_min: float = 0.15
    x_max: float = 0.85
    y_min: float = 0.15
    y_max: float = 0.85
    smoothing_alpha: float = 0.35
    sensitivity: float = 1.0
    acceleration_gain: float = 0.5
    acceleration_threshold: float = 0.04


class VirtualMouse:
    """Maps normalized index-finger coordinates to smoothed OS cursor movement."""

    def __init__(
        self,
        config: Optional[VirtualMouseConfig] = None,
        backend: Optional[MouseBackend] = None,
    ) -> None:
        """Initialize VirtualMouse with calibration bounds and platform backend."""
        self.config = config or VirtualMouseConfig()
        self._validate_config(self.config)
        self.backend: MouseBackend = backend or create_default_mouse_backend()

        self._cursor_x: Optional[float] = None
        self._cursor_y: Optional[float] = None
        self._prev_norm: Optional[Tuple[float, float]] = None

    @staticmethod
    def _validate_config(cfg: VirtualMouseConfig) -> None:
        if cfg.active_hand not in ("Left", "Right"):
            raise ValueError("active_hand must be 'Left' or 'Right'.")
        if not (0.0 <= cfg.x_min < cfg.x_max <= 1.0):
            raise ValueError("Invalid X calibration bounds.")
        if not (0.0 <= cfg.y_min < cfg.y_max <= 1.0):
            raise ValueError("Invalid Y calibration bounds.")
        if not (0.0 < cfg.smoothing_alpha <= 1.0):
            raise ValueError("smoothing_alpha must be in (0.0, 1.0].")
        if cfg.sensitivity <= 0.0:
            raise ValueError("sensitivity must be positive.")

    def set_calibration(
        self, x_min: float, y_min: float, x_max: float, y_max: float
    ) -> None:
        """Update the active camera-frame calibration region."""
        updated = VirtualMouseConfig(
            active_hand=self.config.active_hand,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            smoothing_alpha=self.config.smoothing_alpha,
            sensitivity=self.config.sensitivity,
            acceleration_gain=self.config.acceleration_gain,
            acceleration_threshold=self.config.acceleration_threshold,
        )
        self._validate_config(updated)
        self.config = updated

    def set_active_hand(self, hand: str) -> None:
        """Switch cursor tracking between 'Left' and 'Right' hands."""
        if hand not in ("Left", "Right"):
            raise ValueError("hand must be 'Left' or 'Right'.")
        self.config = VirtualMouseConfig(
            active_hand=hand,
            x_min=self.config.x_min,
            x_max=self.config.x_max,
            y_min=self.config.y_min,
            y_max=self.config.y_max,
            smoothing_alpha=self.config.smoothing_alpha,
            sensitivity=self.config.sensitivity,
            acceleration_gain=self.config.acceleration_gain,
            acceleration_threshold=self.config.acceleration_threshold,
        )
        self.reset()

    def reset(self) -> None:
        """Reset cursor smoothing state."""
        self._cursor_x = None
        self._cursor_y = None
        self._prev_norm = None

    def update_from_frame(
        self, tracked_frame: TrackedHandsFrame
    ) -> Optional[Tuple[int, int]]:
        """Track the selected hand's index tip and move the OS cursor."""
        hand: Optional[HandLandmarks] = (
            tracked_frame.left_hand
            if self.config.active_hand == "Left"
            else tracked_frame.right_hand
        )
        if hand is None:
            self._prev_norm = None
            return None

        tip = hand.get_landmark(_INDEX_TIP_ID)
        return self.move_to_normalized(tip.x, tip.y)

    def move_to_normalized(self, norm_x: float, norm_y: float) -> Tuple[int, int]:
        """Map normalized (x, y) into screen space with smoothing & acceleration."""
        screen_w, screen_h = self.backend.get_screen_size()
        cfg = self.config

        # Map calibration box -> [0.0, 1.0]
        rel_x = (norm_x - cfg.x_min) / (cfg.x_max - cfg.x_min)
        rel_y = (norm_y - cfg.y_min) / (cfg.y_max - cfg.y_min)

        # Apply sensitivity around screen center (0.5, 0.5)
        rel_x = 0.5 + (rel_x - 0.5) * cfg.sensitivity
        rel_y = 0.5 + (rel_y - 0.5) * cfg.sensitivity

        target_x = max(0.0, min(float(screen_w - 1), rel_x * (screen_w - 1)))
        target_y = max(0.0, min(float(screen_h - 1), rel_y * (screen_h - 1)))

        # Dynamic acceleration: increase effective alpha on fast hand motion
        alpha = cfg.smoothing_alpha
        if self._prev_norm is not None:
            step = math.hypot(norm_x - self._prev_norm[0], norm_y - self._prev_norm[1])
            if step > cfg.acceleration_threshold:
                boost = min(
                    1.0 - alpha,
                    (step - cfg.acceleration_threshold) * cfg.acceleration_gain * 5.0,
                )
                alpha = min(1.0, alpha + boost)
        self._prev_norm = (norm_x, norm_y)

        if self._cursor_x is None or self._cursor_y is None:
            self._cursor_x, self._cursor_y = target_x, target_y
        else:
            self._cursor_x = alpha * target_x + (1.0 - alpha) * self._cursor_x
            self._cursor_y = alpha * target_y + (1.0 - alpha) * self._cursor_y

        final_x = max(0, min(screen_w - 1, int(round(self._cursor_x))))
        final_y = max(0, min(screen_h - 1, int(round(self._cursor_y))))
        self.backend.move_cursor(final_x, final_y)
        return final_x, final_y

    def handle_action(self, ctx: GestureOSContext) -> str:
        """GestureOSDispatcher handler for cursor movement."""
        if ctx.tracked_frame is None:
            return "No frame."
        pos = self.update_from_frame(ctx.tracked_frame)
        return f"Cursor -> {pos}" if pos else "Hand not visible."
