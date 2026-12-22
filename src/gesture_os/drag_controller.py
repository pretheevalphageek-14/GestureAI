"""Gesture-based drag-and-drop controller with hold confirmation and safe release."""

from __future__ import annotations

import ctypes
import math
import sys
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Protocol

from src.gesture_os.virtual_mouse import VirtualMouse
from src.tracking.landmark_tracker import HandLandmarks, TrackedHandsFrame

_WRIST_ID = 0
_THUMB_TIP_ID = 4
_INDEX_TIP_ID = 8
_MIDDLE_MCP_ID = 9


class DragState(str, Enum):
    """Lifecycle states of a drag-and-drop operation."""

    IDLE = "idle"
    PENDING = "pending"
    DRAGGING = "dragging"


class DragBackend(Protocol):
    """Platform adapter for mouse button press/release during drag-and-drop."""

    def mouse_down(self) -> None:
        """Press and hold the primary mouse button."""

    def mouse_up(self) -> None:
        """Release the primary mouse button."""


class WindowsDragBackend:
    """Native Windows drag backend using user32.mouse_event."""

    _LEFTDOWN = 0x0002
    _LEFTUP = 0x0004

    def mouse_down(self) -> None:
        ctypes.windll.user32.mouse_event(self._LEFTDOWN, 0, 0, 0, 0)

    def mouse_up(self) -> None:
        ctypes.windll.user32.mouse_event(self._LEFTUP, 0, 0, 0, 0)


class NullDragBackend:
    """Safe no-op fallback for unsupported or headless environments."""

    def mouse_down(self) -> None:
        return None

    def mouse_up(self) -> None:
        return None


def create_default_drag_backend() -> DragBackend:
    """Select the appropriate DragBackend for the current platform."""
    if sys.platform == "win32":
        return WindowsDragBackend()
    return NullDragBackend()


@dataclass(frozen=True)
class DragConfig:
    """Configuration for drag initiation hold time and accidental drag prevention."""

    active_hand: str = "Right"
    pinch_threshold: float = 0.28
    release_hysteresis: float = 1.35
    hold_duration_sec: float = 0.35
    drop_grace_frames: int = 3


class DragController:
    """Manages hold-to-drag, cursor movement during drag, and safe release-to-drop."""

    def __init__(
        self,
        config: Optional[DragConfig] = None,
        backend: Optional[DragBackend] = None,
        virtual_mouse: Optional[VirtualMouse] = None,
    ) -> None:
        """Initialize DragController with hold thresholds and optional VirtualMouse."""
        self.config = config or DragConfig()
        self.backend: DragBackend = backend or create_default_drag_backend()
        self.virtual_mouse = virtual_mouse

        self.state: DragState = DragState.IDLE
        self._pinch_start_ts: Optional[float] = None
        self._missing_frames: int = 0

    def force_release(self, _reason: str = "") -> None:
        """Immediately release mouse button if dragging (e.g., on emergency stop)."""
        if self.state == DragState.DRAGGING:
            self.backend.mouse_up()
        self.state = DragState.IDLE
        self._pinch_start_ts = None
        self._missing_frames = 0

    def process_frame(
        self, tracked_frame: TrackedHandsFrame, timestamp: float
    ) -> DragState:
        """Update drag state machine from current hand landmarks."""
        hand: Optional[HandLandmarks] = (
            tracked_frame.left_hand
            if self.config.active_hand == "Left"
            else tracked_frame.right_hand
        )
        if hand is None:
            self._missing_frames += 1
            if self._missing_frames > self.config.drop_grace_frames:
                self.force_release("hand_lost")
            return self.state

        self._missing_frames = 0
        lms = hand.landmarks
        palm_scale = max(
            math.hypot(
                lms[_MIDDLE_MCP_ID].x - lms[_WRIST_ID].x,
                lms[_MIDDLE_MCP_ID].y - lms[_WRIST_ID].y,
            ),
            1e-6,
        )
        pinch_ratio = (
            math.hypot(
                lms[_THUMB_TIP_ID].x - lms[_INDEX_TIP_ID].x,
                lms[_THUMB_TIP_ID].y - lms[_INDEX_TIP_ID].y,
            )
            / palm_scale
        )

        release_thresh = self.config.pinch_threshold * self.config.release_hysteresis
        if pinch_ratio <= self.config.pinch_threshold:
            if self.state == DragState.IDLE:
                self.state = DragState.PENDING
                self._pinch_start_ts = timestamp
            elif (
                self.state == DragState.PENDING
                and self._pinch_start_ts is not None
                and (timestamp - self._pinch_start_ts) >= self.config.hold_duration_sec
            ):
                self.backend.mouse_down()
                self.state = DragState.DRAGGING
            elif self.state == DragState.DRAGGING and self.virtual_mouse is not None:
                self.virtual_mouse.update_from_frame(tracked_frame)
        elif pinch_ratio >= release_thresh:
            if self.state == DragState.DRAGGING:
                self.backend.mouse_up()
            self.state = DragState.IDLE
            self._pinch_start_ts = None

        return self.state
