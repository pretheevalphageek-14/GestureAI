"""Context-aware gesture intelligence, conflict resolution, and confidence calibration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

from src.recognition.gesture_classifier import HandGestureSummary, UnifiedGestureOutput
from src.recognition.two_hand_gesture import CombinedGestureResult


@dataclass(frozen=True)
class GestureIntelligenceConfig:
    """Configurable thresholds for context-aware prioritization and calibration."""

    min_static_confidence: float = 0.55
    min_dynamic_confidence: float = 0.65
    gesture_os_min_confidence: float = 0.70
    conflict_margin_threshold: float = 0.12
    unknown_palm_penalty: float = 0.90
    dynamic_priority_margin: float = 0.05


@dataclass(frozen=True)
class GestureConflict:
    """Structured record of a detected recognition conflict and how it was resolved."""

    target: str  # "Left", "Right", or "Combined"
    candidates: Tuple[str, ...]
    winner: str
    reason: str


@dataclass(frozen=True)
class ConflictResolution:
    """Result of resolving a single hand's competing gesture signals."""

    summary: HandGestureSummary
    conflict: Optional[GestureConflict]
    raw_confidence: float
    calibrated_confidence: float
    rejected_to_unknown: bool


@dataclass(frozen=True)
class IntelligentGestureOutput:
    """Enhanced recognition output with calibrated confidences and conflict diagnostics."""

    output: UnifiedGestureOutput
    active_mode: str
    conflicts: Tuple[GestureConflict, ...]
    calibration_factors: Dict[str, float]


class GestureIntelligenceEngine:
    """Applies context-aware prioritization, conflict detection, and calibration."""

    def __init__(self, config: Optional[GestureIntelligenceConfig] = None) -> None:
        self.config = config or GestureIntelligenceConfig()
        self._last_mode: str = "recognition"

    def calibrate_confidence(
        self,
        raw_confidence: float,
        gesture_type: str,
        palm_facing: str,
        active_mode: str,
    ) -> float:
        """Calibrate raw rule/ML confidence using hand visibility and context."""
        conf = max(0.0, min(1.0, float(raw_confidence)))
        if conf == 0.0:
            return 0.0

        factor = 1.0
        if palm_facing in ("unknown", "sideways"):
            factor *= self.config.unknown_palm_penalty
        if active_mode == "gesture_os" and gesture_type == "dynamic":
            # Dynamic gestures in OS mode require slightly stronger certainty
            factor *= 0.95
        return round(max(0.0, min(1.0, conf * factor)), 4)

    def resolve_hand(
        self,
        summary: Optional[HandGestureSummary],
        active_mode: str,
    ) -> Optional[ConflictResolution]:
        """Resolve static vs dynamic competition and unknown-gesture rejection for one hand."""
        if summary is None:
            return None

        has_static = summary.static_gesture not in ("none", "unknown", "")
        has_dynamic = summary.dynamic_gesture not in ("none", "unknown", "")
        conflict: Optional[GestureConflict] = None

        chosen_gesture = summary.gesture
        chosen_type = summary.gesture_type
        raw_conf = summary.confidence

        # Detect static vs dynamic conflict on the same hand
        if has_static and has_dynamic and summary.static_gesture != summary.dynamic_gesture:
            if active_mode == "gesture_os" and summary.gesture_type == "dynamic":
                # In OS mode, require dynamic confidence to clearly beat static floor
                if raw_conf < self.config.gesture_os_min_confidence:
                    chosen_gesture = summary.static_gesture
                    chosen_type = "static"
                    conflict = GestureConflict(
                        target=summary.hand,
                        candidates=(summary.static_gesture, summary.dynamic_gesture),
                        winner=chosen_gesture,
                        reason="OS mode favored stable static pose over low-margin dynamic motion",
                    )
                else:
                    conflict = GestureConflict(
                        target=summary.hand,
                        candidates=(summary.static_gesture, summary.dynamic_gesture),
                        winner=chosen_gesture,
                        reason="Dynamic motion exceeded OS mode confidence floor",
                    )
            else:
                conflict = GestureConflict(
                    target=summary.hand,
                    candidates=(summary.static_gesture, summary.dynamic_gesture),
                    winner=chosen_gesture,
                    reason="Prioritized completed dynamic gesture over simultaneous static pose",
                )

        calibrated = self.calibrate_confidence(
            raw_conf, chosen_type, summary.palm_facing, active_mode
        )

        # Context-aware unknown gesture floor
        min_req = (
            self.config.gesture_os_min_confidence
            if active_mode == "gesture_os"
            else (
                self.config.min_dynamic_confidence
                if chosen_type == "dynamic"
                else self.config.min_static_confidence
            )
        )

        rejected = False
        if chosen_gesture in ("none", "unknown", "") or calibrated < min_req:
            chosen_gesture = "unknown"
            chosen_type = "none"
            calibrated = 0.0
            rejected = True

        updated = replace(
            summary,
            gesture=chosen_gesture,
            gesture_type=chosen_type,
            confidence=calibrated,
        )
        return ConflictResolution(
            summary=updated,
            conflict=conflict,
            raw_confidence=round(float(raw_conf), 4),
            calibrated_confidence=calibrated,
            rejected_to_unknown=rejected,
        )

    def enhance(
        self,
        output: UnifiedGestureOutput,
        active_mode: str = "recognition",
    ) -> IntelligentGestureOutput:
        """Enhance a UnifiedGestureOutput with intelligence calibration & conflict resolution."""
        self._last_mode = active_mode
        left_res = self.resolve_hand(output.left_hand, active_mode)
        right_res = self.resolve_hand(output.right_hand, active_mode)

        conflicts: List[GestureConflict] = []
        cal_factors: Dict[str, float] = {}

        if left_res is not None:
            if left_res.conflict is not None:
                conflicts.append(left_res.conflict)
            if left_res.raw_confidence > 0:
                cal_factors["Left"] = round(
                    left_res.calibrated_confidence / left_res.raw_confidence, 3
                )

        if right_res is not None:
            if right_res.conflict is not None:
                conflicts.append(right_res.conflict)
            if right_res.raw_confidence > 0:
                cal_factors["Right"] = round(
                    right_res.calibrated_confidence / right_res.raw_confidence, 3
                )

        combined = output.combined_gesture
        # If one hand was rejected to unknown and combined gesture requires both hands, downgrade
        if combined.detected and (
            (left_res and left_res.rejected_to_unknown)
            or (right_res and right_res.rejected_to_unknown)
        ):
            if combined.confidence < self.config.min_static_confidence:
                combined = replace(
                    combined,
                    name="none",
                    detected=False,
                    confidence=0.0,
                    left_gesture=left_res.summary.gesture if left_res else "none",
                    right_gesture=right_res.summary.gesture if right_res else "none",
                )
                conflicts.append(
                    GestureConflict(
                        target="Combined",
                        candidates=(output.combined_gesture.name, "none"),
                        winner="none",
                        reason="Suppressed low-confidence combined gesture",
                    )
                )

        enhanced_output = UnifiedGestureOutput(
            timestamp=output.timestamp,
            hands_detected=output.hands_detected,
            combined_finger_count=output.combined_finger_count,
            left_hand=left_res.summary if left_res else None,
            right_hand=right_res.summary if right_res else None,
            combined_gesture=combined,
            processing_time_ms=output.processing_time_ms,
        )

        return IntelligentGestureOutput(
            output=enhanced_output,
            active_mode=active_mode,
            conflicts=tuple(conflicts),
            calibration_factors=cal_factors,
        )
