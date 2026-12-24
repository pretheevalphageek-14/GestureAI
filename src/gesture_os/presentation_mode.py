"""Presentation Mode controller: debounced slide navigation + pinch laser pointer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from src.gesture_os.mode_manager import InteractionMode, InteractionModeManager
from src.gesture_os.os_core import GestureOSDispatcher, OSExecutionState
from src.gesture_os.virtual_keyboard import KeyboardBackend, create_default_keyboard_backend
from src.gesture_os.virtual_mouse import VirtualMouse
from src.recognition.prediction_smoother import StabilizedGestureOutput
from src.tracking.landmark_tracker import TrackedHandsFrame


@dataclass
class PresentationConfig:
    """Configuration for Presentation Mode."""

    controlling_hand: str = "Right"
    slide_cooldown_sec: float = 0.9
    min_confidence: float = 0.65


class PresentationModeController:
    """Controls PowerPoint/slide navigation and laser pointer safely."""

    def __init__(
        self,
        dispatcher: GestureOSDispatcher,
        mode_manager: InteractionModeManager,
        virtual_mouse: VirtualMouse,
        keyboard_backend: Optional[KeyboardBackend] = None,
        config: Optional[PresentationConfig] = None,
    ) -> None:
        self._dispatcher = dispatcher
        self._mode_manager = mode_manager
        self._mouse = virtual_mouse
        self._kb = keyboard_backend or create_default_keyboard_backend()
        self.config = config or PresentationConfig()

        self._last_slide_ts: float = -10.0
        self.laser_active: bool = False
        self.last_slide_action: Optional[str] = None
        self.laser_xy: Optional[tuple[float, float]] = None

        self._mode_manager.register_cancel_hook(
            InteractionMode.PRESENTATION, self._on_mode_cancelled
        )

    def _on_mode_cancelled(self, reason: str) -> None:
        self.laser_active = False
        self.laser_xy = None

    def process_frame(
        self,
        stabilized: StabilizedGestureOutput,
        tracked_frame: TrackedHandsFrame,
    ) -> Dict[str, object]:
        if (
            self._dispatcher.state != OSExecutionState.ACTIVE
            or self._mode_manager.active_mode != InteractionMode.PRESENTATION
        ):
            self.laser_active = False
            return self.get_state()

        ts = stabilized.raw.timestamp
        hand = next(
            (h for h in tracked_frame.hands if h.handedness == self.config.controlling_hand),
            None,
        )
        if hand is None:
            self.laser_active = False
            self.laser_xy = None
            return self.get_state()

        summary = (
            stabilized.raw.right_hand
            if self.config.controlling_hand == "Right"
            else stabilized.raw.left_hand
        )
        dynamic = summary.dynamic_gesture if summary else "none"
        static = (
            stabilized.right_gesture if self.config.controlling_hand == "Right" else stabilized.left_gesture
        ) or "none"
        conf = summary.confidence if summary else 0.0

        # Horizontal swipe for next/previous slide with strict cooldown
        if conf >= self.config.min_confidence and (ts - self._last_slide_ts) >= self.config.slide_cooldown_sec:
            if dynamic == "swipe_right":
                try:
                    self._kb.press_key("RIGHT")
                    self.last_slide_action = "next_slide"
                except Exception:
                    self.last_slide_action = "next_slide_unavailable"
                self._last_slide_ts = ts
            elif dynamic == "swipe_left":
                try:
                    self._kb.press_key("LEFT")
                    self.last_slide_action = "prev_slide"
                except Exception:
                    self.last_slide_action = "prev_slide_unavailable"
                self._last_slide_ts = ts

        # Pinch activates laser pointer tracking
        if static == "pinch":
            self.laser_active = True
            ix, iy = float(hand.landmarks[8].x), float(hand.landmarks[8].y)
            self.laser_xy = (ix, iy)
            self._mouse.move_to_normalized(ix, iy)
        else:
            self.laser_active = False
            self.laser_xy = None

        return self.get_state()

    def get_state(self) -> Dict[str, object]:
        return {
            "active": self._mode_manager.active_mode == InteractionMode.PRESENTATION,
            "laser_active": self.laser_active,
            "laser_xy": list(self.laser_xy) if self.laser_xy else None,
            "last_slide_action": self.last_slide_action,
        }
