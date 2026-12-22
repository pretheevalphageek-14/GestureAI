"""Intelligent dual-hand finger counting module."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Sequence

from config.settings import FingerCountingConfig
from src.recognition.finger_detector import (
    FINGER_NAMES,
    FingerState,
    HandFingerStates,
)


@dataclass(frozen=True)
class HandFingerCount:
    """Finger counting result for a single observed hand."""

    hand: str
    count: int
    extended_fingers: tuple[str, ...]
    finger_states: Dict[str, FingerState]
    confidence: float


@dataclass(frozen=True)
class DualHandFingerCount:
    """Combined finger counting output for both hands."""

    left_hand: Optional[HandFingerCount]
    right_hand: Optional[HandFingerCount]
    combined_count: int
    hands_detected: int
    confidence: float

    def to_dict(self) -> Dict[str, object]:
        """Serialize dual-hand finger count into a structured dictionary."""
        return {
            "hands_detected": self.hands_detected,
            "combined_count": self.combined_count,
            "confidence": self.confidence,
            "left_hand": (
                {
                    "count": self.left_hand.count,
                    "extended_fingers": list(self.left_hand.extended_fingers),
                    "fingers": {
                        k: v.value for k, v in self.left_hand.finger_states.items()
                    },
                    "confidence": self.left_hand.confidence,
                }
                if self.left_hand is not None
                else None
            ),
            "right_hand": (
                {
                    "count": self.right_hand.count,
                    "extended_fingers": list(self.right_hand.extended_fingers),
                    "fingers": {
                        k: v.value for k, v in self.right_hand.finger_states.items()
                    },
                    "confidence": self.right_hand.confidence,
                }
                if self.right_hand is not None
                else None
            ),
        }


class FingerCounter:
    """Counts extended fingers independently per hand (0-5) and combined (0-10)."""

    def __init__(self, config: Optional[FingerCountingConfig] = None) -> None:
        """Initialize the finger counter with partial-state and smoothing rules."""
        self.config = config or FingerCountingConfig()
        if self.config.partial_finger_policy not in ("exclude", "include"):
            raise ValueError("partial_finger_policy must be 'exclude' or 'include'.")
        if self.config.smoothing_window < 1:
            raise ValueError("smoothing_window must be at least 1.")

        self._history: Dict[str, Deque[int]] = {
            "Left": deque(maxlen=self.config.smoothing_window),
            "Right": deque(maxlen=self.config.smoothing_window),
        }

    def count_frame(
        self, hand_states: Sequence[HandFingerStates]
    ) -> DualHandFingerCount:
        """Count extended fingers for all observed hands in a frame.

        Missing hands remain None (never reported as a 0-finger closed fist).
        Duplicate handedness labels in the same frame are deduplicated by
        keeping the detection with highest average finger confidence.
        """
        best_by_hand = self._deduplicate_by_handedness(hand_states)

        left_result = self._process_side("Left", best_by_hand.get("Left"))
        right_result = self._process_side("Right", best_by_hand.get("Right"))

        observed = [r for r in (left_result, right_result) if r is not None]
        combined_count = sum(r.count for r in observed)
        avg_conf = (
            round(sum(r.confidence for r in observed) / len(observed), 3)
            if observed
            else 0.0
        )

        return DualHandFingerCount(
            left_hand=left_result,
            right_hand=right_result,
            combined_count=combined_count,
            hands_detected=len(observed),
            confidence=avg_conf,
        )

    def reset(self) -> None:
        """Clear temporal smoothing history for both hands."""
        for hist in self._history.values():
            hist.clear()

    def _process_side(
        self, side: str, state: Optional[HandFingerStates]
    ) -> Optional[HandFingerCount]:
        if state is None:
            self._history[side].clear()
            return None

        extended = tuple(
            name for name in FINGER_NAMES if self._is_counted(state.fingers[name])
        )
        raw_count = len(extended)

        self._history[side].append(raw_count)
        stable_count = self._mode_count(self._history[side], fallback=raw_count)

        known_confs = [
            state.confidences[name]
            for name in FINGER_NAMES
            if state.fingers[name] != FingerState.UNKNOWN
        ]
        hand_conf = (
            round(sum(known_confs) / len(known_confs), 3) if known_confs else 0.0
        )

        return HandFingerCount(
            hand=side,
            count=stable_count,
            extended_fingers=extended,
            finger_states=dict(state.fingers),
            confidence=hand_conf,
        )

    def _is_counted(self, state: FingerState) -> bool:
        if state == FingerState.EXTENDED:
            return True
        if (
            state == FingerState.PARTIALLY_EXTENDED
            and self.config.partial_finger_policy == "include"
        ):
            return True
        return False

    @staticmethod
    def _deduplicate_by_handedness(
        hand_states: Sequence[HandFingerStates],
    ) -> Dict[str, HandFingerStates]:
        selected: Dict[str, HandFingerStates] = {}
        selected_score: Dict[str, float] = {}

        for hs in hand_states:
            if hs.hand not in ("Left", "Right"):
                continue
            avg_score = sum(hs.confidences.values()) / max(len(hs.confidences), 1)
            if hs.hand not in selected or avg_score > selected_score[hs.hand]:
                selected[hs.hand] = hs
                selected_score[hs.hand] = avg_score

        return selected

    @staticmethod
    def _mode_count(history: Deque[int], fallback: int) -> int:
        if len(history) <= 1:
            return fallback
        most_common_val, freq = Counter(history).most_common(1)[0]
        # Prefer latest value on tie
        if list(history).count(fallback) == freq:
            return fallback
        return most_common_val
