"""Optional Auto-Lock controller using local face/body presence on existing frames."""

from __future__ import annotations

import ctypes
import logging
import sys
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional

import cv2
import numpy as np

from src.gesture_os.os_core import GestureOSDispatcher, OSExecutionState

logger = logging.getLogger(__name__)


@dataclass
class AutoLockConfig:
    """Configuration for optional presence-based Auto-Lock (OFF by default)."""

    enabled: bool = False  # Default MUST be OFF
    absence_grace_sec: float = 2.0
    inactivity_timeout_sec: float = 30.0
    countdown_sec: float = 10.0


class LocalFacePresenceDetector:
    """Local OpenCV Haar face detector (never uses hand detection as presence)."""

    def __init__(self) -> None:
        cascade_path = getattr(cv2.data, "haarcascades", "") + "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(cascade_path)
        if self._cascade.empty():
            raise RuntimeError(f"Failed to load local face cascade at '{cascade_path}'.")

    def detect_present(self, bgr_frame: np.ndarray) -> bool:
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        faces = self._cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
        return len(faces) > 0


class AutoLockController:
    """Safe optional automatic screen-lock with visible cancellable countdown."""

    def __init__(
        self,
        dispatcher: GestureOSDispatcher,
        presence_detector: Optional[Callable[[np.ndarray], bool]] = None,
        lock_fn: Optional[Callable[[], bool]] = None,
        config: Optional[AutoLockConfig] = None,
    ) -> None:
        self._dispatcher = dispatcher
        self.config = config or AutoLockConfig()
        self._lock_fn = lock_fn or self._default_lock
        self._detector_error: Optional[str] = None

        if presence_detector is not None:
            self._detector = presence_detector
        else:
            try:
                self._detector = LocalFacePresenceDetector().detect_present
            except Exception as exc:
                self._detector = None
                self._detector_error = str(exc)

        self.user_present: bool = True
        self.countdown_active: bool = False
        self.countdown_remaining_sec: float = 0.0
        self.locked_triggered: bool = False

        self._absence_started_ts: Optional[float] = None
        self._countdown_started_ts: Optional[float] = None
        self._manually_cancelled_until_presence: bool = False

    @staticmethod
    def _default_lock() -> bool:
        if sys.platform == "win32":
            return bool(ctypes.windll.user32.LockWorkStation())
        return False

    def set_enabled(self, enabled: bool) -> None:
        """Explicit user opt-in / opt-out."""
        self.config.enabled = bool(enabled)
        if not self.config.enabled:
            self.cancel_countdown("disabled")

    def configure(
        self,
        *,
        enabled: Optional[bool] = None,
        inactivity_timeout_sec: Optional[float] = None,
        countdown_sec: Optional[float] = None,
    ) -> None:
        if inactivity_timeout_sec is not None:
            self.config.inactivity_timeout_sec = max(5.0, float(inactivity_timeout_sec))
        if countdown_sec is not None:
            self.config.countdown_sec = max(3.0, float(countdown_sec))
        if enabled is not None:
            self.set_enabled(enabled)

    def cancel_countdown(self, reason: str = "manual_cancel") -> None:
        self.countdown_active = False
        self.countdown_remaining_sec = 0.0
        self._countdown_started_ts = None
        self._absence_started_ts = None
        if reason == "manual_cancel":
            self._manually_cancelled_until_presence = True

    def process_frame(
        self,
        bgr_frame: np.ndarray,
        now: Optional[float] = None,
    ) -> Dict[str, object]:
        ts = time.monotonic() if now is None else now
        if (
            not self.config.enabled
            or self._dispatcher.state != OSExecutionState.ACTIVE
        ):
            self.cancel_countdown("os_inactive_or_disabled")
            self._manually_cancelled_until_presence = False
            return self.get_state()

        if self._detector is None:
            # Fail safely if presence detector is unavailable
            self.cancel_countdown("detector_unavailable")
            return self.get_state()

        try:
            present = bool(self._detector(bgr_frame))
            self._detector_error = None
        except Exception as exc:
            # Never lock when detection errors out
            self._detector_error = str(exc)
            self.cancel_countdown("detector_error")
            return self.get_state()

        self.user_present = present
        if present:
            self._manually_cancelled_until_presence = False
            self._absence_started_ts = None
            if self.countdown_active:
                self.cancel_countdown("presence_returned")
            return self.get_state()

        if self._manually_cancelled_until_presence:
            return self.get_state()

        # Absence persists only after absence_grace_sec + inactivity_timeout_sec
        if self._absence_started_ts is None:
            self._absence_started_ts = ts
            return self.get_state()

        absent_elapsed = ts - self._absence_started_ts
        required_wait = self.config.absence_grace_sec + self.config.inactivity_timeout_sec
        if absent_elapsed < required_wait:
            return self.get_state()

        if not self.countdown_active:
            self.countdown_active = True
            self._countdown_started_ts = ts
            self.countdown_remaining_sec = self.config.countdown_sec
            return self.get_state()

        assert self._countdown_started_ts is not None
        elapsed_cd = ts - self._countdown_started_ts
        self.countdown_remaining_sec = max(0.0, self.config.countdown_sec - elapsed_cd)
        if self.countdown_remaining_sec <= 0.0:
            self.countdown_active = False
            self.locked_triggered = bool(self._lock_fn())
            self._absence_started_ts = None
            self._countdown_started_ts = None

        return self.get_state()

    def get_state(self) -> Dict[str, object]:
        return {
            "enabled": self.config.enabled,
            "os_active": self._dispatcher.state == OSExecutionState.ACTIVE,
            "user_present": self.user_present,
            "countdown_active": self.countdown_active,
            "countdown_remaining_sec": round(self.countdown_remaining_sec, 1),
            "inactivity_timeout_sec": self.config.inactivity_timeout_sec,
            "countdown_sec": self.config.countdown_sec,
            "absence_grace_sec": self.config.absence_grace_sec,
            "detector_available": self._detector is not None and self._detector_error is None,
            "detector_error": self._detector_error,
            "locked_triggered": self.locked_triggered,
        }
