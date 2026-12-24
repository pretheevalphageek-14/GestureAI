"""Quick Pause controller separate from Emergency Stop."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from src.gesture_os.os_core import GestureOSDispatcher, OSExecutionState
from src.recognition.prediction_smoother import StabilizedGestureOutput

logger = logging.getLogger(__name__)


@dataclass
class QuickPauseConfig:
    """Configuration for intentional Quick Pause / Resume."""

    toggle_gesture: str = "two_hand_os_pause"
    hold_sec: float = 0.6
    cooldown_sec: float = 1.2
    require_intentional_resume: bool = True


class QuickPauseController:
    """Dedicated pause/resume state machine that never overrides Emergency Stop."""

    def __init__(
        self,
        dispatcher: GestureOSDispatcher,
        config: Optional[QuickPauseConfig] = None,
    ) -> None:
        self._dispatcher = dispatcher
        self.config = config or QuickPauseConfig()
        self._hold_start: Optional[float] = None
        self._last_toggle_ts: float = -10.0

    @property
    def is_paused(self) -> bool:
        return self._dispatcher.state == OSExecutionState.PAUSED

    def pause(self, reason: str = "quick_pause") -> bool:
        """Pause Gesture OS if currently ACTIVE. Never overrides Emergency Stop."""
        if self._dispatcher.state == OSExecutionState.EMERGENCY_STOPPED:
            return False
        if self._dispatcher.state == OSExecutionState.ACTIVE:
            self._dispatcher.pause()
            logger.info("Gesture OS paused (%s).", reason)
            return True
        return False

    def resume(self, reason: str = "intentional_resume") -> bool:
        """Resume Gesture OS ONLY from PAUSED. Never overrides Emergency Stop or DISABLED."""
        if self._dispatcher.state != OSExecutionState.PAUSED:
            return False
        self._dispatcher.enable()
        logger.info("Gesture OS resumed (%s).", reason)
        return True

    def process_frame(
        self,
        stabilized: StabilizedGestureOutput,
        contextual_shortcut: Optional[str] = None,
    ) -> bool:
        """Check for intentional hold of the Quick Pause gesture."""
        if self._dispatcher.state in (
            OSExecutionState.DISABLED,
            OSExecutionState.EMERGENCY_STOPPED,
        ):
            self._hold_start = None
            return False

        ts = stabilized.raw.timestamp
        if (ts - self._last_toggle_ts) < self.config.cooldown_sec:
            return False

        active_combined = contextual_shortcut or (
            stabilized.combined_gesture
            if stabilized.combined_gesture and stabilized.combined_gesture != "none"
            else (
                stabilized.raw.combined_gesture.name
                if stabilized.raw.combined_gesture and stabilized.raw.combined_gesture.detected
                else None
            )
        )
        if active_combined == self.config.toggle_gesture:
            if self._hold_start is None:
                self._hold_start = ts
            elif (ts - self._hold_start) >= self.config.hold_sec:
                self._hold_start = None
                self._last_toggle_ts = ts
                if self._dispatcher.state == OSExecutionState.ACTIVE:
                    return self.pause("gesture_toggle")
                if self._dispatcher.state == OSExecutionState.PAUSED:
                    return self.resume("gesture_toggle")
        else:
            self._hold_start = None
        return False

    def get_state(self) -> dict:
        return {
            "is_paused": self.is_paused,
            "os_state": self._dispatcher.state.value,
            "toggle_gesture": self.config.toggle_gesture,
            "hold_sec": self.config.hold_sec,
        }
