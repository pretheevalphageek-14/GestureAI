"""Unified dual-hand gesture classification engine coordinating all Phase 2 modules."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional

from config.settings import AppConfig, DEFAULT_CONFIG
from src.recognition.dynamic_gesture import (
    DynamicGestureRecognizer,
    DynamicGestureResult,
)
from src.recognition.finger_counter import FingerCounter
from src.recognition.finger_detector import FingerStateDetector
from src.recognition.orientation_detector import (
    HandOrientation,
    OrientationDetector,
)
from src.recognition.static_gesture import (
    CustomGestureRule,
    StaticGestureRecognizer,
    StaticGestureResult,
)
from src.recognition.two_hand_gesture import (
    CombinedGestureResult,
    CustomCombinedRule,
    TwoHandGestureRecognizer,
)
from src.tracking.landmark_tracker import TrackedHandsFrame


@dataclass(frozen=True)
class HandGestureSummary:
    """Unified recognition summary for a single hand."""

    hand: str
    finger_count: int
    gesture: str
    gesture_type: str  # "dynamic", "static", or "none"
    confidence: float
    finger_states: Dict[str, str]
    palm_facing: str
    static_gesture: str
    dynamic_gesture: str

    def to_dict(self) -> Dict[str, object]:
        """Serialize per-hand summary."""
        return {
            "hand": self.hand,
            "finger_count": self.finger_count,
            "gesture": self.gesture,
            "gesture_type": self.gesture_type,
            "confidence": self.confidence,
            "finger_states": dict(self.finger_states),
            "palm_facing": self.palm_facing,
            "static_gesture": self.static_gesture,
            "dynamic_gesture": self.dynamic_gesture,
        }


@dataclass(frozen=True)
class UnifiedGestureOutput:
    """Complete structured gesture recognition output for a single frame."""

    timestamp: float
    hands_detected: int
    combined_finger_count: int
    left_hand: Optional[HandGestureSummary]
    right_hand: Optional[HandGestureSummary]
    combined_gesture: CombinedGestureResult
    processing_time_ms: float

    def to_dict(self) -> Dict[str, object]:
        """Serialize unified recognition output into a JSON-ready dictionary."""
        return {
            "timestamp": self.timestamp,
            "hands_detected": self.hands_detected,
            "combined_finger_count": self.combined_finger_count,
            "left_hand": self.left_hand.to_dict() if self.left_hand else None,
            "right_hand": self.right_hand.to_dict() if self.right_hand else None,
            "combined_gesture": self.combined_gesture.to_dict(),
            "processing_time_ms": self.processing_time_ms,
        }


class UnifiedGestureClassifier:
    """Central recognition engine coordinating all Phase 2 sub-modules."""

    def __init__(self, config: AppConfig = DEFAULT_CONFIG) -> None:
        """Initialize all Phase 2 recognition sub-engines."""
        self.config = config
        self.finger_detector = FingerStateDetector(config.finger_detection)
        self.finger_counter = FingerCounter(config.finger_counting)
        self.orientation_detector = OrientationDetector()
        self.static_recognizer = StaticGestureRecognizer()
        self.dynamic_recognizer = DynamicGestureRecognizer(config.dynamic_gesture)
        self.two_hand_recognizer = TwoHandGestureRecognizer()

    def register_custom_static_gesture(self, rule: CustomGestureRule) -> None:
        """Register a custom static gesture rule."""
        self.static_recognizer.register_custom_gesture(rule)

    def register_custom_combined_gesture(self, rule: CustomCombinedRule) -> None:
        """Register a custom two-hand combined gesture rule."""
        self.two_hand_recognizer.register_custom_rule(rule)

    def reset(self) -> None:
        """Reset all stateful sub-engines."""
        self.finger_counter.reset()
        self.orientation_detector.reset()
        self.dynamic_recognizer.reset()
        self.two_hand_recognizer.reset()

    def classify(
        self,
        tracked_frame: TrackedHandsFrame,
        timestamp: Optional[float] = None,
        is_mirrored: Optional[bool] = None,
    ) -> UnifiedGestureOutput:
        """Run the full Phase 2 recognition pipeline on a TrackedHandsFrame."""
        start = time.perf_counter()
        ts = time.perf_counter() if timestamp is None else timestamp
        mirrored = self.config.camera.mirror if is_mirrored is None else is_mirrored

        # 1. Finger states & counting
        finger_states_list = self.finger_detector.detect_frame(tracked_frame)
        finger_states_by_side = {fs.hand: fs for fs in finger_states_list}
        finger_counts = self.finger_counter.count_frame(finger_states_list)

        # 2. Hand orientation & dual-hand spatial layout
        spatial = self.orientation_detector.analyze_frame(
            tracked_frame, is_mirrored=mirrored
        )

        # 3. Static gesture per hand
        static_by_side: Dict[str, Optional[StaticGestureResult]] = {
            "Left": None,
            "Right": None,
        }
        for side, hand, orient in (
            ("Left", tracked_frame.left_hand, spatial.left_hand),
            ("Right", tracked_frame.right_hand, spatial.right_hand),
        ):
            if hand is not None and side in finger_states_by_side:
                static_by_side[side] = self.static_recognizer.recognize_hand(
                    hand, finger_states_by_side[side], orient
                )

        # 4. Dynamic gesture per hand
        dynamic_by_side = self.dynamic_recognizer.update_frame(tracked_frame, ts)

        # 5. Two-hand combined gesture
        combined = self.two_hand_recognizer.recognize(
            static_by_side["Left"],
            static_by_side["Right"],
            spatial,
            dynamic_by_side["Left"],
            dynamic_by_side["Right"],
        )

        # 6. Build prioritized per-hand summaries
        left_summary = self._build_hand_summary(
            "Left",
            finger_counts.left_hand.count if finger_counts.left_hand else None,
            static_by_side["Left"],
            dynamic_by_side["Left"],
            spatial.left_hand,
        )
        right_summary = self._build_hand_summary(
            "Right",
            finger_counts.right_hand.count if finger_counts.right_hand else None,
            static_by_side["Right"],
            dynamic_by_side["Right"],
            spatial.right_hand,
        )

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return UnifiedGestureOutput(
            timestamp=ts,
            hands_detected=finger_counts.hands_detected,
            combined_finger_count=finger_counts.combined_count,
            left_hand=left_summary,
            right_hand=right_summary,
            combined_gesture=combined,
            processing_time_ms=elapsed_ms,
        )

    @staticmethod
    def _build_hand_summary(
        side: str,
        finger_count: Optional[int],
        static_res: Optional[StaticGestureResult],
        dynamic_res: Optional[DynamicGestureResult],
        orient: Optional[HandOrientation],
    ) -> Optional[HandGestureSummary]:
        if static_res is None or finger_count is None:
            return None

        # Prioritize completed dynamic gestures over static poses
        if dynamic_res is not None and dynamic_res.completed:
            primary_gesture = dynamic_res.gesture
            gesture_type = "dynamic"
            confidence = dynamic_res.confidence
        elif static_res.detected:
            primary_gesture = static_res.gesture
            gesture_type = "static"
            confidence = static_res.confidence
        else:
            primary_gesture = "unknown"
            gesture_type = "none"
            confidence = 0.0

        return HandGestureSummary(
            hand=side,
            finger_count=finger_count,
            gesture=primary_gesture,
            gesture_type=gesture_type,
            confidence=confidence,
            finger_states={k: v.value for k, v in static_res.finger_states.items()},
            palm_facing=orient.palm_facing.value if orient else "unknown",
            static_gesture=static_res.gesture,
            dynamic_gesture=dynamic_res.gesture if dynamic_res else "none",
        )
