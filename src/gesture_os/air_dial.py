"""Air Dial controller: pinch + hand rotation for smooth volume and brightness adjustment."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from src.gesture_os.brightness_controller import BrightnessController
from src.gesture_os.mode_manager import InteractionMode, InteractionModeManager
from src.gesture_os.os_core import GestureOSDispatcher, OSExecutionState
from src.gesture_os.volume_controller import VolumeController
from src.recognition.prediction_smoother import StabilizedGestureOutput
from src.tracking.landmark_tracker import TrackedHandsFrame


@dataclass
class AirDialConfig:
    """Configuration for pinch-and-rotate Air Dial."""

    controlling_hand: str = "Right"
    target: str = "volume"  # "volume" or "brightness"
    sensitivity: float = 1.0
    dead_zone_deg: float = 4.0
    max_step_deg: float = 35.0
    smoothing_alpha: float = 0.4
    pinch_threshold: float = 0.28


class AirDialController:
    """Interactive Air Dial controlled via pinch + rotation angle."""

    def __init__(
        self,
        dispatcher: GestureOSDispatcher,
        mode_manager: InteractionModeManager,
        volume_controller: VolumeController,
        brightness_controller: BrightnessController,
        config: Optional[AirDialConfig] = None,
    ) -> None:
        self._dispatcher = dispatcher
        self._mode_manager = mode_manager
        self._volume = volume_controller
        self._brightness = brightness_controller
        self.config = config or AirDialConfig()

        self._last_angle_deg: Optional[float] = None
        self._smoothed_delta: float = 0.0
        self._accumulated_value: float = 0.5
        self._paused_on_hand_loss: bool = False

        self._mode_manager.register_cancel_hook(
            InteractionMode.AIR_DIAL, self._on_mode_cancelled
        )

    def _on_mode_cancelled(self, reason: str) -> None:
        self._last_angle_deg = None
        self._smoothed_delta = 0.0
        self._paused_on_hand_loss = False

    def set_target(self, target: str) -> None:
        if target not in ("volume", "brightness"):
            raise ValueError("Air Dial target must be 'volume' or 'brightness'.")
        self.config.target = target

    def process_frame(
        self,
        stabilized: StabilizedGestureOutput,
        tracked_frame: TrackedHandsFrame,
    ) -> Dict[str, object]:
        if (
            self._dispatcher.state != OSExecutionState.ACTIVE
            or self._mode_manager.active_mode != InteractionMode.AIR_DIAL
        ):
            self._last_angle_deg = None
            return self.get_state()

        hand = next(
            (h for h in tracked_frame.hands if h.handedness == self.config.controlling_hand),
            None,
        )
        if hand is None:
            self._last_angle_deg = None
            self._paused_on_hand_loss = True
            return self.get_state()
        self._paused_on_hand_loss = False

        # Check pinch between thumb tip (4) and index tip (8)
        thumb = hand.landmarks[4]
        index = hand.landmarks[8]
        wrist = hand.landmarks[0]
        mcp = hand.landmarks[9]
        palm = math.hypot(mcp.x - wrist.x, mcp.y - wrist.y) or 1e-6
        pinch_ratio = math.hypot(thumb.x - index.x, thumb.y - index.y) / palm

        if pinch_ratio > self.config.pinch_threshold:
            self._last_angle_deg = None
            return self.get_state()

        # Angle from wrist (0) to middle MCP (9)
        angle_deg = math.degrees(math.atan2(mcp.y - wrist.y, mcp.x - wrist.x))
        if self._last_angle_deg is None:
            self._last_angle_deg = angle_deg
            return self.get_state()

        # Unwrap angle delta to [-180, 180] and clamp sudden jumps
        delta = (angle_deg - self._last_angle_deg + 180.0) % 360.0 - 180.0
        self._last_angle_deg = angle_deg
        delta = max(-self.config.max_step_deg, min(self.config.max_step_deg, delta))

        if abs(delta) < self.config.dead_zone_deg:
            return self.get_state()

        alpha = self.config.smoothing_alpha
        self._smoothed_delta = alpha * delta + (1.0 - alpha) * self._smoothed_delta
        step = (self._smoothed_delta / 180.0) * self.config.sensitivity
        self._accumulated_value = max(0.0, min(1.0, self._accumulated_value + step))

        if self.config.target == "volume":
            steps = max(1, int(round(abs(step) * 20)))
            if step > 0:
                self._volume.backend.volume_up(steps=steps)
            elif step < 0:
                self._volume.backend.volume_down(steps=steps)
        else:
            if self._brightness.is_supported():
                self._brightness.backend.set_brightness(int(round(self._accumulated_value * 100)))

        return self.get_state()

    def get_state(self) -> Dict[str, object]:
        return {
            "active": self._mode_manager.active_mode == InteractionMode.AIR_DIAL,
            "target": self.config.target,
            "value": round(self._accumulated_value, 3),
            "paused_on_hand_loss": self._paused_on_hand_loss,
            "sensitivity": self.config.sensitivity,
            "dead_zone_deg": self.config.dead_zone_deg,
        }
