"""Webcam gesture recording studio built on Phase 1 camera and tracking."""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.custom_gestures.gesture_manager import (
    CustomGestureDefinition,
    HandednessRequirement,
)
from src.tracking.landmark_tracker import HandLandmarks, TrackedHandsFrame
from src.vision.visualizer import HandVisualizer


class RecordingStatus(str, Enum):
    """Lifecycle states of the gesture recorder."""

    IDLE = "idle"
    RECORDING = "recording"
    PAUSED = "paused"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class RecordedFrame:
    """Single captured frame of normalized dual-hand landmarks."""

    timestamp: float
    left_landmarks: Optional[Tuple[Tuple[float, float, float], ...]]
    right_landmarks: Optional[Tuple[Tuple[float, float, float], ...]]
    hands_detected: int
    inter_hand_distance: Optional[float]

    @property
    def has_left(self) -> bool:
        return self.left_landmarks is not None

    @property
    def has_right(self) -> bool:
        return self.right_landmarks is not None


@dataclass(frozen=True)
class RecordedSample:
    """A recorded gesture sample ready for dataset collection."""

    sample_id: str
    gesture_id: str
    gesture_name: str
    category: str
    handedness: str
    session_id: str
    frames: Tuple[RecordedFrame, ...]
    duration_sec: float
    is_valid: bool
    rejection_reason: Optional[str] = None


@dataclass
class RecordingConfig:
    """Configurable parameters for gesture recording sessions."""

    sample_duration_sec: float = 2.0
    target_samples: int = 10
    min_frames_static: int = 3
    min_frames_dynamic: int = 8
    max_missing_ratio: float = 0.25


class GestureRecorder:
    """Captures single-hand and dual-hand gesture samples from TrackedHandsFrame."""

    def __init__(
        self,
        gesture: CustomGestureDefinition,
        config: Optional[RecordingConfig] = None,
        session_id: Optional[str] = None,
        visualizer: Optional[HandVisualizer] = None,
    ) -> None:
        """Initialize recording studio for a specific CustomGestureDefinition."""
        self.gesture = gesture
        self.config = config or RecordingConfig()
        self.session_id = session_id or f"ses_{uuid.uuid4().hex[:10]}"
        self.visualizer = visualizer or HandVisualizer()

        self.status: RecordingStatus = RecordingStatus.IDLE
        self._current_frames: List[RecordedFrame] = []
        self._total_frames_seen: int = 0
        self._missing_frames_seen: int = 0
        self._start_time: Optional[float] = None
        self._pause_started: Optional[float] = None
        self._paused_accumulated: float = 0.0
        self._samples: List[RecordedSample] = []

    @property
    def sample_count(self) -> int:
        """Number of valid samples recorded in this session."""
        return sum(1 for s in self._samples if s.is_valid)

    @property
    def all_samples(self) -> Tuple[RecordedSample, ...]:
        """All recorded samples (valid and invalid) in this session."""
        return tuple(self._samples)

    def start_recording(self, timestamp: Optional[float] = None) -> None:
        """Begin recording a new sample."""
        now = time.perf_counter() if timestamp is None else timestamp
        self._current_frames = []
        self._total_frames_seen = 0
        self._missing_frames_seen = 0
        self._start_time = now
        self._pause_started = None
        self._paused_accumulated = 0.0
        self.status = RecordingStatus.RECORDING

    def pause_recording(self, timestamp: Optional[float] = None) -> None:
        """Pause an active recording."""
        if self.status != RecordingStatus.RECORDING:
            return
        self._pause_started = time.perf_counter() if timestamp is None else timestamp
        self.status = RecordingStatus.PAUSED

    def resume_recording(self, timestamp: Optional[float] = None) -> None:
        """Resume a paused recording."""
        if self.status != RecordingStatus.PAUSED or self._pause_started is None:
            return
        now = time.perf_counter() if timestamp is None else timestamp
        self._paused_accumulated += max(0.0, now - self._pause_started)
        self._pause_started = None
        self.status = RecordingStatus.RECORDING

    def cancel_recording(self) -> None:
        """Cancel the in-progress sample without saving it."""
        self._current_frames = []
        self._total_frames_seen = 0
        self._missing_frames_seen = 0
        self._start_time = None
        self._pause_started = None
        self._paused_accumulated = 0.0
        self.status = RecordingStatus.CANCELLED

    def elapsed_duration(self, timestamp: Optional[float] = None) -> float:
        """Return active recording duration in seconds (excluding paused time)."""
        if self._start_time is None:
            return 0.0
        now = time.perf_counter() if timestamp is None else timestamp
        paused = self._paused_accumulated
        if self.status == RecordingStatus.PAUSED and self._pause_started is not None:
            paused += max(0.0, now - self._pause_started)
        return max(0.0, now - self._start_time - paused)

    def process_frame(
        self, tracked_frame: TrackedHandsFrame, timestamp: Optional[float] = None
    ) -> Optional[RecordedSample]:
        """Process one tracked frame; auto-completes when duration is reached."""
        if self.status != RecordingStatus.RECORDING:
            return None

        now = time.perf_counter() if timestamp is None else timestamp
        self._total_frames_seen += 1

        if self._meets_hand_requirement(tracked_frame):
            self._current_frames.append(self._snapshot(tracked_frame, now))
        else:
            self._missing_frames_seen += 1

        if self.elapsed_duration(now) >= self.config.sample_duration_sec:
            return self.stop_recording(timestamp=now)
        return None

    def stop_recording(
        self, timestamp: Optional[float] = None
    ) -> Optional[RecordedSample]:
        """Stop the current recording, validate quality, and store the sample."""
        if self.status not in (RecordingStatus.RECORDING, RecordingStatus.PAUSED):
            return None

        duration = round(self.elapsed_duration(timestamp), 3)
        is_valid, reason = self._validate_sample()

        sample = RecordedSample(
            sample_id=f"smp_{uuid.uuid4().hex[:12]}",
            gesture_id=self.gesture.gesture_id,
            gesture_name=self.gesture.name,
            category=self.gesture.category.value,
            handedness=self.gesture.handedness.value,
            session_id=self.session_id,
            frames=tuple(self._current_frames),
            duration_sec=duration,
            is_valid=is_valid,
            rejection_reason=reason,
        )
        self._samples.append(sample)
        self._current_frames = []
        self._start_time = None
        self.status = RecordingStatus.COMPLETED
        return sample

    def render_preview(
        self,
        frame_bgr: np.ndarray,
        tracked_frame: TrackedHandsFrame,
        fps: float,
        timestamp: Optional[float] = None,
    ) -> np.ndarray:
        """Render camera preview with hand landmarks and recording HUD."""
        canvas = self.visualizer.render(
            frame_bgr, tracked_frame, fps=fps, camera_status="STUDIO"
        )
        elapsed = self.elapsed_duration(timestamp)
        banner = (
            f"REC [{self.status.value.upper()}] | {self.gesture.name} "
            f"({self.gesture.category.value}) | "
            f"Samples: {self.sample_count}/{self.config.target_samples} | "
            f"Time: {elapsed:.1f}/{self.config.sample_duration_sec:.1f}s"
        )
        color = (0, 0, 255) if self.status == RecordingStatus.RECORDING else (0, 215, 255)
        cv2.putText(
            canvas,
            banner,
            (12, canvas.shape[0] - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            2,
            cv2.LINE_AA,
        )
        return canvas

    def _meets_hand_requirement(self, tracked: TrackedHandsFrame) -> bool:
        req = self.gesture.handedness
        if req == HandednessRequirement.BOTH:
            return tracked.left_hand is not None and tracked.right_hand is not None
        if req == HandednessRequirement.LEFT:
            return tracked.left_hand is not None
        if req == HandednessRequirement.RIGHT:
            return tracked.right_hand is not None
        return len(tracked.hands) >= 1

    def _validate_sample(self) -> Tuple[bool, Optional[str]]:
        if self._total_frames_seen == 0:
            return False, "No frames captured."

        missing_ratio = self._missing_frames_seen / self._total_frames_seen
        if missing_ratio > self.config.max_missing_ratio:
            return (
                False,
                f"Required hand(s) missing in {missing_ratio:.0%} of frames.",
            )

        min_req = (
            self.config.min_frames_dynamic
            if self.gesture.category.gesture_type == "dynamic"
            else self.config.min_frames_static
        )
        if len(self._current_frames) < min_req:
            return (
                False,
                f"Too few valid frames ({len(self._current_frames)} < {min_req}).",
            )

        return True, None

    @staticmethod
    def _snapshot(tracked: TrackedHandsFrame, ts: float) -> RecordedFrame:
        left_pts = (
            tuple(lm.normalized for lm in tracked.left_hand.landmarks)
            if tracked.left_hand is not None
            else None
        )
        right_pts = (
            tuple(lm.normalized for lm in tracked.right_hand.landmarks)
            if tracked.right_hand is not None
            else None
        )
        inter_dist: Optional[float] = None
        if left_pts is not None and right_pts is not None:
            lx = sum(left_pts[i][0] for i in (0, 1, 5, 9, 13, 17)) / 6.0
            ly = sum(left_pts[i][1] for i in (0, 1, 5, 9, 13, 17)) / 6.0
            rx = sum(right_pts[i][0] for i in (0, 1, 5, 9, 13, 17)) / 6.0
            ry = sum(right_pts[i][1] for i in (0, 1, 5, 9, 13, 17)) / 6.0
            inter_dist = round(math.hypot(rx - lx, ry - ly), 4)

        return RecordedFrame(
            timestamp=ts,
            left_landmarks=left_pts,
            right_landmarks=right_pts,
            hands_detected=len(tracked.hands),
            inter_hand_distance=inter_dist,
        )
