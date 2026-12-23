"""ISL Number Recognition (0-10 single & dual-hand) and number sequence tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.isl.isl_architecture import (
    ISLSignRegistry,
    SignCategory,
    SignDefinition,
    SignHandMode,
    SignMotionType,
)
from src.recognition.finger_counter import FingerCounter
from src.recognition.finger_detector import FingerStateDetector
from src.tracking.landmark_tracker import TrackedHandsFrame


def register_isl_numbers(registry: ISLSignRegistry) -> None:
    """Register ISL number signs 0-10 in ISLSignRegistry."""
    for num in range(0, 6):
        registry.register(
            SignDefinition(
                sign_id=f"isl_num_{num}",
                label=str(num),
                category=SignCategory.NUMBER,
                hand_mode=SignHandMode.SINGLE_HAND,
                motion_type=SignMotionType.STATIC,
                description=f"ISL single-hand number '{num}'",
                reference_source="ISLRTC Standard ISL Numerals",
            )
        )
    for num in range(6, 11):
        registry.register(
            SignDefinition(
                sign_id=f"isl_num_{num}",
                label=str(num),
                category=SignCategory.NUMBER,
                hand_mode=SignHandMode.DUAL_HAND,
                motion_type=SignMotionType.STATIC,
                description=f"ISL two-hand combined number '{num}'",
                reference_source="ISLRTC Standard ISL Numerals",
            )
        )


@dataclass(frozen=True)
class NumberPrediction:
    """Structured output for ISL number recognition."""

    number: Optional[int]
    label: str
    confidence: float
    detected: bool
    hand_mode: str


class ISLNumberRecognizer:
    """Recognizes 0-5 (single-hand) and 6-10 (two-hand) ISL numbers + sequences."""

    def __init__(
        self,
        min_confidence: float = 0.65,
        sequence_cooldown_sec: float = 0.8,
    ) -> None:
        self.min_confidence = min_confidence
        self.sequence_cooldown_sec = sequence_cooldown_sec
        self.finger_detector = FingerStateDetector()
        self.finger_counter = FingerCounter()

        self.sequence: List[str] = []
        self._last_num: Optional[str] = None
        self._last_ts: float = -1e9

    def reset_sequence(self) -> None:
        self.sequence.clear()
        self._last_num = None
        self._last_ts = -1e9
        self.finger_counter.reset()

    def predict(
        self,
        tracked_frame: TrackedHandsFrame,
        _features: Dict[str, Optional[np.ndarray]],
        timestamp: float = 0.0,
    ) -> Optional[Tuple[str, float]]:
        """ISLClassifierBackend-compatible prediction returning (number_str, confidence)."""
        res = self.recognize(tracked_frame, timestamp=timestamp)
        if not res.detected:
            return None
        return (res.label, res.confidence)

    def recognize(
        self, tracked_frame: TrackedHandsFrame, timestamp: float = 0.0
    ) -> NumberPrediction:
        """Classify 0-5 (1 hand) or 0-10 (2 hands) and append to sequence buffer."""
        if len(tracked_frame.hands) == 0:
            self.finger_counter.reset()
            return NumberPrediction(None, "unknown", 0.0, False, "none")

        states = self.finger_detector.detect_frame(tracked_frame)
        counts = self.finger_counter.count_frame(states)

        if counts.hands_detected == 0 or counts.confidence < self.min_confidence:
            return NumberPrediction(
                None, "unknown", counts.confidence, False, "none"
            )

        value = counts.combined_count
        label = str(value)
        mode = "dual_hand" if counts.hands_detected == 2 else "single_hand"

        if (
            label != self._last_num
            or (timestamp - self._last_ts) >= self.sequence_cooldown_sec
        ):
            self.sequence.append(label)
            self._last_num = label
            self._last_ts = timestamp

        return NumberPrediction(
            number=value,
            label=label,
            confidence=counts.confidence,
            detected=True,
            hand_mode=mode,
        )

    @property
    def sequence_text(self) -> str:
        """Return recognized number sequence as a concatenated string."""
        return "".join(self.sequence)
