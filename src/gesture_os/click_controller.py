"""Click system with pinch confirmation, hysteresis, cooldown, and OS adapter."""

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
_MIDDLE_TIP_ID = 12


class ClickBackend(Protocol):
    """Platform adapter interface for mouse button clicks."""

    def left_click(self) -> None:
        """Perform a primary (left) mouse click."""

    def double_click(self) -> None:
        """Perform a primary double-click."""

    def right_click(self) -> None:
        """Perform a secondary (right) mouse click."""


class WindowsClickBackend:
    """Native Windows mouse click backend using user32.mouse_event."""

    _LEFTDOWN = 0x0002
    _LEFTUP = 0x0004
    _RIGHTDOWN = 0x0008
    _RIGHTUP = 0x0010

    def left_click(self) -> None:
        u32 = ctypes.windll.user32
        u32.mouse_event(self._LEFTDOWN, 0, 0, 0, 0)
        u32.mouse_event(self._LEFTUP, 0, 0, 0, 0)

    def double_click(self) -> None:
        self.left_click()
        self.left_click()

    def right_click(self) -> None:
        u32 = ctypes.windll.user32
        u32.mouse_event(self._RIGHTDOWN, 0, 0, 0, 0)
        u32.mouse_event(self._RIGHTUP, 0, 0, 0, 0)


class NullClickBackend:
    """Safe no-op fallback for unsupported or headless environments."""

    def left_click(self) -> None:
        return None

    def double_click(self) -> None:
        return None

    def right_click(self) -> None:
        return None


def create_default_click_backend() -> ClickBackend:
    """Select the appropriate ClickBackend for the current platform."""
    if sys.platform == "win32":
        return WindowsClickBackend()
    return NullClickBackend()


@dataclass(frozen=True)
class ClickConfig:
    """Configuration for pinch-to-click confirmation and anti-accidental-click rules."""

    active_hand: str = "Right"
    pinch_threshold: float = 0.28
    release_hysteresis: float = 1.35
    confirm_frames: int = 2
    cooldown_sec: float = 0.35
    double_click_window_sec: float = 0.55


class ClickController:
    """Handles left, double, and right clicks with confirmation and cooldowns."""

    def __init__(
        self,
        config: Optional[ClickConfig] = None,
        backend: Optional[ClickBackend] = None,
    ) -> None:
        """Initialize ClickController with thresholds and platform backend."""
        self.config = config or ClickConfig()
        self._validate_config(self.config)
        self.backend: ClickBackend = backend or create_default_click_backend()

        self._left_pinch_frames = 0
        self._left_is_down = False
        self._last_left_click_ts = -1e9
        self._pending_double_ts = -1e9

        self._right_pinch_frames = 0
        self._right_is_down = False
        self._last_right_click_ts = -1e9

    @staticmethod
    def _validate_config(cfg: ClickConfig) -> None:
        if cfg.active_hand not in ("Left", "Right"):
            raise ValueError("active_hand must be 'Left' or 'Right'.")
        if cfg.pinch_threshold <= 0.0:
            raise ValueError("pinch_threshold must be positive.")
        if cfg.release_hysteresis < 1.0:
            raise ValueError("release_hysteresis must be >= 1.0.")
        if cfg.confirm_frames < 1:
            raise ValueError("confirm_frames must be at least 1.")

    def set_pinch_threshold(self, threshold: float) -> None:
        """Adjust the normalized pinch threshold dynamically."""
        if threshold <= 0.0:
            raise ValueError("pinch_threshold must be positive.")
        self.config = ClickConfig(
            active_hand=self.config.active_hand,
            pinch_threshold=threshold,
            release_hysteresis=self.config.release_hysteresis,
            confirm_frames=self.config.confirm_frames,
            cooldown_sec=self.config.cooldown_sec,
            double_click_window_sec=self.config.double_click_window_sec,
        )

    def reset(self) -> None:
        """Reset pinch confirmation and hysteresis state."""
        self._left_pinch_frames = 0
        self._left_is_down = False
        self._right_pinch_frames = 0
        self._right_is_down = False

    def process_frame(
        self, tracked_frame: TrackedHandsFrame, timestamp: float
    ) -> Optional[str]:
        """Inspect thumb-index (left) and thumb-middle (right) pinch ratios."""
        hand: Optional[HandLandmarks] = (
            tracked_frame.left_hand
            if self.config.active_hand == "Left"
            else tracked_frame.right_hand
        )
        if hand is None:
            self.reset()
            return None

        lms = hand.landmarks
        palm_scale = max(
            math.hypot(
                lms[_MIDDLE_MCP_ID].x - lms[_WRIST_ID].x,
                lms[_MIDDLE_MCP_ID].y - lms[_WRIST_ID].y,
            ),
            1e-6,
        )
        idx_ratio = (
            math.hypot(
                lms[_THUMB_TIP_ID].x - lms[_INDEX_TIP_ID].x,
                lms[_THUMB_TIP_ID].y - lms[_INDEX_TIP_ID].y,
            )
            / palm_scale
        )
        mid_ratio = (
            math.hypot(
                lms[_THUMB_TIP_ID].x - lms[_MIDDLE_TIP_ID].x,
                lms[_THUMB_TIP_ID].y - lms[_MIDDLE_TIP_ID].y,
            )
            / palm_scale
        )

        # 1. Left / Double click via thumb-index pinch
        release_thresh = self.config.pinch_threshold * self.config.release_hysteresis
        if idx_ratio <= self.config.pinch_threshold:
            self._left_pinch_frames += 1
            if (
                not self._left_is_down
                and self._left_pinch_frames >= self.config.confirm_frames
                and (timestamp - self._last_left_click_ts) >= self.config.cooldown_sec
            ):
                self._left_is_down = True
                self._last_left_click_ts = timestamp
                if (timestamp - self._pending_double_ts) <= self.config.double_click_window_sec:
                    self._pending_double_ts = -1e9
                    self.backend.double_click()
                    return "double_click"
                self._pending_double_ts = timestamp
                self.backend.left_click()
                return "left_click"
        elif idx_ratio >= release_thresh:
            self._left_pinch_frames = 0
            self._left_is_down = False

        # 2. Right click via thumb-middle pinch
        if mid_ratio <= self.config.pinch_threshold:
            self._right_pinch_frames += 1
            if (
                not self._right_is_down
                and self._right_pinch_frames >= self.config.confirm_frames
                and (timestamp - self._last_right_click_ts) >= self.config.cooldown_sec
            ):
                self._right_is_down = True
                self._last_right_click_ts = timestamp
                self.backend.right_click()
                return "right_click"
        elif mid_ratio >= release_thresh:
            self._right_pinch_frames = 0
            self._right_is_down = False

        return None

    def handle_left_click(self, _ctx: GestureOSContext) -> str:
        self.backend.left_click()
        return "left_click"

    def handle_double_click(self, _ctx: GestureOSContext) -> str:
        self.backend.double_click()
        return "double_click"

    def handle_right_click(self, _ctx: GestureOSContext) -> str:
        self.backend.right_click()
        return "right_click"
