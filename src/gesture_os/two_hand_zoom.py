"""Two-Hand Zoom controller using inter-hand distance from existing TrackedHandsFrame."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional

from src.gesture_os.mode_manager import InteractionMode, InteractionModeManager
from src.gesture_os.os_core import GestureOSDispatcher, OSExecutionState
from src.gesture_os.scroll_controller import ScrollController
from src.gesture_os.virtual_keyboard import KeyboardBackend, create_default_keyboard_backend
from src.recognition.prediction_smoother import StabilizedGestureOutput
from src.tracking.landmark_tracker import TrackedHandsFrame


@dataclass
class TwoHandZoomConfig:
    """Configuration for two-hand pinch/spread zoom."""

    sensitivity: float = 1.0
    dead_zone: float = 0.03
    smoothing_alpha: float = 0.4
    cooldown_sec: float = 0.12


class TwoHandZoomController:
    """Zooms photos, maps, and web pages using distance between two tracked hands."""

    def __init__(
        self,
        dispatcher: GestureOSDispatcher,
        mode_manager: InteractionModeManager,
        scroll_controller: ScrollController,
        keyboard_backend: Optional[KeyboardBackend] = None,
        zoom_callback: Optional[Callable[[int], None]] = None,
        config: Optional[TwoHandZoomConfig] = None,
    ) -> None:
        self._dispatcher = dispatcher
        self._mode_manager = mode_manager
        self._scroll = scroll_controller
        self._kb = keyboard_backend or create_default_keyboard_backend()
        self._zoom_callback = zoom_callback
        self.config = config or TwoHandZoomConfig()

        self._neutral_distance: Optional[float] = None
        self._smoothed_distance: Optional[float] = None
        self._last_zoom_ts: float = -10.0
        self.zoom_scale: float = 1.0
        self.last_direction: str = "neutral"

        self._mode_manager.register_cancel_hook(
            InteractionMode.TWO_HAND_ZOOM, self._on_mode_cancelled
        )

    def _on_mode_cancelled(self, reason: str) -> None:
        self._neutral_distance = None
        self._smoothed_distance = None
        self.last_direction = "neutral"

    def process_frame(
        self,
        stabilized: StabilizedGestureOutput,
        tracked_frame: TrackedHandsFrame,
    ) -> Dict[str, object]:
        if (
            self._dispatcher.state != OSExecutionState.ACTIVE
            or self._mode_manager.active_mode != InteractionMode.TWO_HAND_ZOOM
        ):
            self._neutral_distance = None
            return self.get_state()

        left = next((h for h in tracked_frame.hands if h.handedness == "Left"), None)
        right = next((h for h in tracked_frame.hands if h.handedness == "Right"), None)
        if left is None or right is None:
            # Safe handling on one-hand loss: reset neutral anchor so re-entry never jumps
            self._neutral_distance = None
            self._smoothed_distance = None
            self.last_direction = "paused_hand_loss"
            return self.get_state()

        dist = math.hypot(
            left.landmarks[9].x - right.landmarks[9].x,
            left.landmarks[9].y - right.landmarks[9].y,
        )
        if self._smoothed_distance is None:
            self._smoothed_distance = dist
        else:
            a = self.config.smoothing_alpha
            self._smoothed_distance = a * dist + (1.0 - a) * self._smoothed_distance

        if self._neutral_distance is None:
            self._neutral_distance = self._smoothed_distance
            self.last_direction = "neutral"
            return self.get_state()

        delta = self._smoothed_distance - self._neutral_distance
        if abs(delta) < self.config.dead_zone:
            self.last_direction = "neutral"
            return self.get_state()

        ts = stabilized.raw.timestamp
        if (ts - self._last_zoom_ts) >= self.config.cooldown_sec:
            steps = max(1, int(abs(delta) * 15.0 * self.config.sensitivity))
            direction = 1 if delta > 0 else -1
            self.zoom_scale = max(0.25, min(4.0, self.zoom_scale + direction * 0.05 * steps))
            self.last_direction = "zoom_in" if direction > 0 else "zoom_out"
            if self._zoom_callback is not None:
                self._zoom_callback(direction * steps)
            else:
                self._kb.press_combo(("CTRL", "ADD" if direction > 0 else "SUBTRACT"))
            self._neutral_distance = self._smoothed_distance
            self._last_zoom_ts = ts

        return self.get_state()

    def get_state(self) -> Dict[str, object]:
        return {
            "active": self._mode_manager.active_mode == InteractionMode.TWO_HAND_ZOOM,
            "zoom_scale": round(self.zoom_scale, 3),
            "last_direction": self.last_direction,
            "sensitivity": self.config.sensitivity,
        }
