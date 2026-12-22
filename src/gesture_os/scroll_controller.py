"""Gesture-activated vertical and horizontal smooth scrolling controller."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from typing import Optional, Protocol, Tuple

from src.gesture_os.os_core import GestureOSContext
from src.tracking.landmark_tracker import HandLandmarks, TrackedHandsFrame

_INDEX_TIP_ID = 8


class ScrollBackend(Protocol):
    """Platform adapter for vertical and horizontal mouse wheel events."""

    def scroll_vertical(self, delta: int) -> None:
        """Scroll vertically (positive = up, negative = down)."""

    def scroll_horizontal(self, delta: int) -> None:
        """Scroll horizontally (positive = right, negative = left)."""


class WindowsScrollBackend:
    """Native Windows scroll backend using user32.mouse_event."""

    _WHEEL = 0x0800
    _HWHEEL = 0x01000

    def scroll_vertical(self, delta: int) -> None:
        if delta != 0:
            ctypes.windll.user32.mouse_event(self._WHEEL, 0, 0, int(delta), 0)

    def scroll_horizontal(self, delta: int) -> None:
        if delta != 0:
            ctypes.windll.user32.mouse_event(self._HWHEEL, 0, 0, int(delta), 0)


class NullScrollBackend:
    """Safe no-op fallback for unsupported or headless environments."""

    def scroll_vertical(self, delta: int) -> None:
        return None

    def scroll_horizontal(self, delta: int) -> None:
        return None


def create_default_scroll_backend() -> ScrollBackend:
    """Select the appropriate ScrollBackend for the current platform."""
    if sys.platform == "win32":
        return WindowsScrollBackend()
    return NullScrollBackend()


@dataclass(frozen=True)
class ScrollConfig:
    """Configuration for scroll activation, speed, smoothing, and cooldown."""

    active_hand: str = "Right"
    activation_gestures: Tuple[str, ...] = ("peace_sign",)
    scroll_speed: float = 1200.0
    smoothing_alpha: float = 0.5
    deadzone: float = 0.008
    cooldown_sec: float = 0.03
    enable_horizontal: bool = True


class ScrollController:
    """Converts hand movement during activation gestures into smooth scrolling."""

    def __init__(
        self,
        config: Optional[ScrollConfig] = None,
        backend: Optional[ScrollBackend] = None,
    ) -> None:
        """Initialize ScrollController with speed and platform backend."""
        self.config = config or ScrollConfig()
        if self.config.scroll_speed <= 0.0:
            raise ValueError("scroll_speed must be positive.")
        self.backend: ScrollBackend = backend or create_default_scroll_backend()

        self._prev_pos: Optional[Tuple[float, float]] = None
        self._smooth_dy: float = 0.0
        self._smooth_dx: float = 0.0
        self._last_scroll_ts: float = -1e9

    def set_scroll_speed(self, speed: float) -> None:
        """Update scroll sensitivity multiplier."""
        if speed <= 0.0:
            raise ValueError("scroll_speed must be positive.")
        self.config = ScrollConfig(
            active_hand=self.config.active_hand,
            activation_gestures=self.config.activation_gestures,
            scroll_speed=speed,
            smoothing_alpha=self.config.smoothing_alpha,
            deadzone=self.config.deadzone,
            cooldown_sec=self.config.cooldown_sec,
            enable_horizontal=self.config.enable_horizontal,
        )

    def reset(self) -> None:
        """Reset previous anchor position and smoothed deltas."""
        self._prev_pos = None
        self._smooth_dy = 0.0
        self._smooth_dx = 0.0

    def process(
        self,
        tracked_frame: TrackedHandsFrame,
        active_gesture: Optional[str],
        timestamp: float,
    ) -> Tuple[int, int]:
        """Compute and emit (horizontal_delta, vertical_delta) if gesture is active."""
        if active_gesture not in self.config.activation_gestures:
            self.reset()
            return (0, 0)

        hand: Optional[HandLandmarks] = (
            tracked_frame.left_hand
            if self.config.active_hand == "Left"
            else tracked_frame.right_hand
        )
        if hand is None:
            self.reset()
            return (0, 0)

        tip = hand.get_landmark(_INDEX_TIP_ID)
        if self._prev_pos is None:
            self._prev_pos = (tip.x, tip.y)
            return (0, 0)

        raw_dx = tip.x - self._prev_pos[0]
        raw_dy = self._prev_pos[1] - tip.y  # Moving hand up (y decreases) -> scroll up (+)
        self._prev_pos = (tip.x, tip.y)

        if (timestamp - self._last_scroll_ts) < self.config.cooldown_sec:
            return (0, 0)

        a = self.config.smoothing_alpha
        self._smooth_dx = a * raw_dx + (1.0 - a) * self._smooth_dx
        self._smooth_dy = a * raw_dy + (1.0 - a) * self._smooth_dy

        v_ticks = (
            int(round(self._smooth_dy * self.config.scroll_speed))
            if abs(self._smooth_dy) >= self.config.deadzone
            else 0
        )
        h_ticks = (
            int(round(self._smooth_dx * self.config.scroll_speed))
            if self.config.enable_horizontal
            and abs(self._smooth_dx) >= self.config.deadzone
            else 0
        )

        if v_ticks != 0:
            self.backend.scroll_vertical(v_ticks)
        if h_ticks != 0:
            self.backend.scroll_horizontal(h_ticks)
        if v_ticks != 0 or h_ticks != 0:
            self._last_scroll_ts = timestamp

        return (h_ticks, v_ticks)

    def handle_action(self, ctx: GestureOSContext) -> str:
        """GestureOSDispatcher handler for gesture-activated scrolling."""
        if ctx.tracked_frame is None:
            return "No frame."
        h, v = self.process(ctx.tracked_frame, ctx.gesture_name, ctx.timestamp)
        return f"Scroll (h={h}, v={v})"
