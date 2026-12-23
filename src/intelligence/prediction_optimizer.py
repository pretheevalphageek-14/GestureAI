"""Temporal prediction optimization, hysteresis, and duplicate suppression."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional

from src.recognition.gesture_classifier import HandGestureSummary, UnifiedGestureOutput


@dataclass(frozen=True)
class OptimizerConfig:
    """Configuration for transition hysteresis and duplicate suppression."""

    confirm_frames: int = 2
    duplicate_cooldown_sec: float = 0.30
    min_transition_confidence: float = 0.58


class _HandTransitionState:
    def __init__(self) -> None:
        self.confirmed_gesture: str = "unknown"
        self.candidate_gesture: str = "unknown"
        self.candidate_streak: int = 0
        self.last_emit_ts: Dict[str, float] = {}


class OptimizedPredictionEngine:
    """Reduces transition flicker, suppresses duplicates, and stabilizes two-hand outputs."""

    def __init__(self, config: Optional[OptimizerConfig] = None) -> None:
        self.config = config or OptimizerConfig()
        self._hands: Dict[str, _HandTransitionState] = {
            "Left": _HandTransitionState(),
            "Right": _HandTransitionState(),
        }

    def reset(self) -> None:
        for state in self._hands.values():
            state.confirmed_gesture = "unknown"
            state.candidate_gesture = "unknown"
            state.candidate_streak = 0
            state.last_emit_ts.clear()

    def _optimize_hand(
        self, summary: Optional[HandGestureSummary], timestamp: float
    ) -> Optional[HandGestureSummary]:
        if summary is None:
            return None

        st = self._hands[summary.hand]
        raw = summary.gesture

        if raw == st.confirmed_gesture:
            st.candidate_gesture = raw
            st.candidate_streak = self.config.confirm_frames
            return summary

        if summary.confidence < self.config.min_transition_confidence and raw != "unknown":
            # Hold previous confirmed gesture if new signal is below transition confidence
            return replace(summary, gesture=st.confirmed_gesture)

        if raw == st.candidate_gesture:
            st.candidate_streak += 1
        else:
            st.candidate_gesture = raw
            st.candidate_streak = 1

        if st.candidate_streak >= self.config.confirm_frames:
            last_ts = st.last_emit_ts.get(raw, -1e9)
            if (
                raw not in ("unknown", "none")
                and (timestamp - last_ts) < self.config.duplicate_cooldown_sec
            ):
                # Suppress rapid duplicate re-trigger of identical gesture
                return replace(summary, gesture=st.confirmed_gesture)

            st.confirmed_gesture = raw
            st.last_emit_ts[raw] = timestamp
            return summary

        return replace(
            summary,
            gesture=st.confirmed_gesture,
            gesture_type="static" if st.confirmed_gesture not in ("unknown", "none") else "none",
        )

    def optimize(self, output: UnifiedGestureOutput) -> UnifiedGestureOutput:
        """Apply transition hysteresis and duplicate suppression across both hands."""
        left = self._optimize_hand(output.left_hand, output.timestamp)
        right = self._optimize_hand(output.right_hand, output.timestamp)
        return UnifiedGestureOutput(
            timestamp=output.timestamp,
            hands_detected=output.hands_detected,
            combined_finger_count=output.combined_finger_count,
            left_hand=left,
            right_hand=right,
            combined_gesture=output.combined_gesture,
            processing_time_ms=output.processing_time_ms,
        )
