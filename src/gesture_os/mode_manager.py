"""Central Single Active Interaction Mode manager for Gesture OS."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, List, Optional

from src.gesture_os.os_core import GestureOSDispatcher, OSExecutionState

logger = logging.getLogger(__name__)


class InteractionMode(str, Enum):
    """Mutually exclusive desktop interaction modes."""

    VIRTUAL_MOUSE = "virtual_mouse"
    GESTURE_WHEEL = "gesture_wheel"
    AIR_DRAWING = "air_drawing"
    PRESENTATION = "presentation"
    AIR_DIAL = "air_dial"
    TWO_HAND_ZOOM = "two_hand_zoom"
    ISL_PRACTICE = "isl_practice"


@dataclass(frozen=True)
class ModeTransition:
    """Recorded transition between interaction modes."""

    previous_mode: InteractionMode
    new_mode: InteractionMode
    reason: str


class InteractionModeManager:
    """Enforces a single active interaction mode and safe cancellation on switch."""

    def __init__(
        self,
        dispatcher: GestureOSDispatcher,
        default_mode: InteractionMode = InteractionMode.VIRTUAL_MOUSE,
    ) -> None:
        self._dispatcher = dispatcher
        self._default_mode = default_mode
        self._active_mode: InteractionMode = default_mode
        self._cancel_hooks: Dict[InteractionMode, List[Callable[[str], None]]] = {}
        self._history: List[ModeTransition] = []

        self._dispatcher.register_emergency_listener(self._on_emergency_stop)

    @property
    def active_mode(self) -> InteractionMode:
        return self._active_mode

    @property
    def is_cursor_suspended(self) -> bool:
        """Virtual mouse cursor is suspended whenever another mode is active or OS is not ACTIVE."""
        if self._dispatcher.state != OSExecutionState.ACTIVE:
            return True
        return self._active_mode != InteractionMode.VIRTUAL_MOUSE

    def register_cancel_hook(
        self, mode: InteractionMode, callback: Callable[[str], None]
    ) -> None:
        """Register a cleanup/cancel callback invoked when leaving `mode`."""
        self._cancel_hooks.setdefault(mode, []).append(callback)

    def switch_mode(
        self, new_mode: InteractionMode, reason: str = "manual"
    ) -> ModeTransition:
        """Switch to `new_mode`, safely cancelling any active state in the previous mode."""
        if (
            self._dispatcher.state == OSExecutionState.EMERGENCY_STOPPED
            and new_mode != self._default_mode
        ):
            raise RuntimeError("Cannot enter interaction mode while Emergency Stop is active.")

        if (
            self._dispatcher.state != OSExecutionState.ACTIVE
            and new_mode not in (self._default_mode, InteractionMode.ISL_PRACTICE)
        ):
            raise RuntimeError(
                f"Cannot activate '{new_mode.value}' while Gesture OS is '{self._dispatcher.state.value}'."
            )

        prev = self._active_mode
        if prev == new_mode:
            return ModeTransition(prev, new_mode, reason)

        self._cancel_mode(prev, reason)
        self._active_mode = new_mode
        transition = ModeTransition(previous_mode=prev, new_mode=new_mode, reason=reason)
        self._history.append(transition)
        if len(self._history) > 50:
            self._history = self._history[-50:]
        logger.info("Interaction mode switched: %s -> %s (%s)", prev.value, new_mode.value, reason)
        return transition

    def restore_default(self, reason: str = "restore_default") -> ModeTransition:
        """Return safely to the default mode (VIRTUAL_MOUSE)."""
        prev = self._active_mode
        if prev != self._default_mode:
            self._cancel_mode(prev, reason)
        self._active_mode = self._default_mode
        transition = ModeTransition(previous_mode=prev, new_mode=self._default_mode, reason=reason)
        if prev != self._default_mode:
            self._history.append(transition)
        return transition

    def _cancel_mode(self, mode: InteractionMode, reason: str) -> None:
        for cb in self._cancel_hooks.get(mode, ()):
            try:
                cb(reason)
            except Exception as exc:
                logger.warning("Mode cancel hook failed for %s: %s", mode.value, exc)

    def _on_emergency_stop(self, reason: str) -> None:
        prev = self._active_mode
        self._cancel_mode(prev, f"emergency_stop: {reason}")
        self._active_mode = self._default_mode
        self._history.append(
            ModeTransition(
                previous_mode=prev,
                new_mode=self._default_mode,
                reason=f"emergency_stop: {reason}",
            )
        )

    def get_state(self) -> Dict[str, object]:
        return {
            "active_mode": self._active_mode.value,
            "cursor_suspended": self.is_cursor_suspended,
            "os_state": self._dispatcher.state.value,
            "recent_transitions": [
                {
                    "from": t.previous_mode.value,
                    "to": t.new_mode.value,
                    "reason": t.reason,
                }
                for t in self._history[-5:]
            ],
        }
