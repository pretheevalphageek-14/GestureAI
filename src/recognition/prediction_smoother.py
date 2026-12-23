"""Prediction smoothing, temporal voting, and gesture event stabilization."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from config.settings import SmoothingConfig
from src.recognition.gesture_classifier import HandGestureSummary, UnifiedGestureOutput


@dataclass(frozen=True)
class GestureEvent:
    """Edge-triggered gesture lifecycle event ('started' or 'ended')."""

    target: str  # "Left", "Right", or "Combined"
    gesture: str
    event_type: str  # "started" or "ended"
    timestamp: float
    confidence: float


@dataclass(frozen=True)
class StabilizedGestureOutput:
    """Stabilized dual-hand gesture output with lifecycle events."""

    raw: UnifiedGestureOutput
    left_gesture: Optional[str]
    left_confidence: float
    right_gesture: Optional[str]
    right_confidence: float
    combined_gesture: str
    combined_confidence: float
    events: Tuple[GestureEvent, ...]

    def to_dict(self) -> Dict[str, object]:
        """Serialize stabilized output."""
        return {
            "timestamp": self.raw.timestamp,
            "hands_detected": self.raw.hands_detected,
            "combined_finger_count": self.raw.combined_finger_count,
            "left_gesture": self.left_gesture,
            "left_confidence": self.left_confidence,
            "right_gesture": self.right_gesture,
            "right_confidence": self.right_confidence,
            "combined_gesture": self.combined_gesture,
            "combined_confidence": self.combined_confidence,
            "events": [
                {
                    "target": e.target,
                    "gesture": e.gesture,
                    "event_type": e.event_type,
                    "timestamp": e.timestamp,
                    "confidence": e.confidence,
                }
                for e in self.events
            ],
        }


@dataclass
class _TargetSmoothingState:
    """Mutable temporal voting and active-gesture state for one target."""

    window: Deque[str] = field(default_factory=deque)
    active_gesture: str = "none"
    active_confidence: float = 0.0
    last_start_time: float = -1e9


class PredictionSmoother:
    """Stabilizes per-hand and combined gesture predictions without excessive lag."""

    def __init__(self, config: Optional[SmoothingConfig] = None) -> None:
        """Initialize independent smoothing buffers for Left, Right, and Combined."""
        resolved = SmoothingConfig() if config is None else config
        if not isinstance(resolved, SmoothingConfig):
            raise TypeError(
                f"PredictionSmoother expects SmoothingConfig, got {type(resolved).__name__}."
            )
        if resolved.static_window_size <= 0 or resolved.combined_window_size <= 0:
            raise ValueError("Smoothing window sizes must be positive integers.")
        if resolved.static_confirm_count <= 0 or resolved.combined_confirm_count <= 0:
            raise ValueError("Smoothing confirm counts must be positive integers.")
        self.config = resolved
        self._targets: Dict[str, _TargetSmoothingState] = {
            "Left": _TargetSmoothingState(
                window=deque(maxlen=self.config.static_window_size)
            ),
            "Right": _TargetSmoothingState(
                window=deque(maxlen=self.config.static_window_size)
            ),
            "Combined": _TargetSmoothingState(
                window=deque(maxlen=self.config.combined_window_size)
            ),
        }

    def smooth(self, output: UnifiedGestureOutput) -> StabilizedGestureOutput:
        """Stabilize raw UnifiedGestureOutput and emit start/end events."""
        events: List[GestureEvent] = []
        ts = output.timestamp

        left_g, left_c = self._update_hand(
            "Left", output.left_hand, ts, events
        )
        right_g, right_c = self._update_hand(
            "Right", output.right_hand, ts, events
        )
        comb_g, comb_c = self._update_combined(output, ts, events)

        return StabilizedGestureOutput(
            raw=output,
            left_gesture=left_g,
            left_confidence=left_c,
            right_gesture=right_g,
            right_confidence=right_c,
            combined_gesture=comb_g,
            combined_confidence=comb_c,
            events=tuple(events),
        )

    def reset(self) -> None:
        """Reset all smoothing windows and active gesture states."""
        for state in self._targets.values():
            state.window.clear()
            state.active_gesture = "none"
            state.active_confidence = 0.0
            state.last_start_time = -1e9

    def _update_hand(
        self,
        side: str,
        summary: Optional[HandGestureSummary],
        ts: float,
        events: List[GestureEvent],
    ) -> Tuple[Optional[str], float]:
        state = self._targets[side]
        if summary is None:
            if state.active_gesture not in ("none", "unknown"):
                events.append(
                    GestureEvent(side, state.active_gesture, "ended", ts, 0.0)
                )
            state.window.clear()
            state.active_gesture = "none"
            state.active_confidence = 0.0
            return None, 0.0

        # Dynamic gestures are already temporally verified; pass through with low latency
        if (
            summary.gesture_type == "dynamic"
            and summary.confidence >= self.config.dynamic_min_confidence
        ):
            self._transition(
                side, state, summary.gesture, summary.confidence, ts, events
            )
            return summary.gesture, summary.confidence

        # Static gestures use confidence-gated moving-window voting
        candidate = (
            summary.gesture
            if summary.gesture_type == "static"
            and summary.confidence >= self.config.static_min_confidence
            else "unknown"
        )
        state.window.append(candidate)

        top_label, freq = Counter(state.window).most_common(1)[0]
        if (
            top_label != "unknown"
            and freq >= self.config.static_confirm_count
        ):
            self._transition(side, state, top_label, summary.confidence, ts, events)
        elif top_label == "unknown" and freq >= self.config.static_confirm_count:
            self._transition(side, state, "unknown", 0.0, ts, events)

        return (
            state.active_gesture if state.active_gesture != "none" else "unknown",
            state.active_confidence,
        )

    def _update_combined(
        self,
        output: UnifiedGestureOutput,
        ts: float,
        events: List[GestureEvent],
    ) -> Tuple[str, float]:
        state = self._targets["Combined"]
        comb = output.combined_gesture
        if not comb.detected or comb.confidence < self.config.combined_min_confidence:
            state.window.append("none")
        else:
            state.window.append(comb.name)

        top_label, freq = Counter(state.window).most_common(1)[0]
        if top_label != "none" and freq >= self.config.combined_confirm_count:
            self._transition("Combined", state, top_label, comb.confidence, ts, events)
        elif top_label == "none" and freq >= self.config.combined_confirm_count:
            self._transition("Combined", state, "none", 0.0, ts, events)

        return state.active_gesture, state.active_confidence

    def _transition(
        self,
        target: str,
        state: _TargetSmoothingState,
        new_gesture: str,
        confidence: float,
        ts: float,
        events: List[GestureEvent],
    ) -> None:
        if new_gesture == state.active_gesture:
            state.active_confidence = confidence
            return

        if state.active_gesture not in ("none", "unknown"):
            events.append(
                GestureEvent(target, state.active_gesture, "ended", ts, 0.0)
            )

        if new_gesture not in ("none", "unknown"):
            if ts - state.last_start_time >= self.config.event_cooldown_sec:
                events.append(
                    GestureEvent(target, new_gesture, "started", ts, confidence)
                )
                state.last_start_time = ts

        state.active_gesture = new_gesture
        state.active_confidence = confidence
