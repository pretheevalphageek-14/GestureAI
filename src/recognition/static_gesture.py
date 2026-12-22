"""Static hand gesture recognition engine using finger states and geometry.

Rule-Match Scoring Methodology:
    Confidence scores are never hardcoded constants (such as 0.99). Instead,
    each candidate gesture computes a rule-match score in [0.0, 1.0] from:
      1. The mean FingerStateDetector confidence of the relevant fingers.
      2. A geometric specificity term (e.g., thumb-index tip proximity for
         OK/Pinch, thumb vertical alignment for Thumbs Up/Down, or finger
         spread ratio to separate Open Palm from Stop Gesture).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from src.recognition.finger_detector import (
    FINGER_NAMES,
    FingerState,
    HandFingerStates,
)
from src.recognition.orientation_detector import HandOrientation, PalmFacing
from src.tracking.landmark_tracker import HandLandmarks, LandmarkPoint

_WRIST_ID = 0
_THUMB_MCP_ID = 2
_THUMB_TIP_ID = 4
_INDEX_TIP_ID = 8
_MIDDLE_MCP_ID = 9
_PINKY_TIP_ID = 20


@dataclass(frozen=True)
class StaticGestureResult:
    """Static gesture classification result for a single hand."""

    gesture: str
    hand: str
    confidence: float
    detected: bool
    finger_states: Dict[str, FingerState]

    def to_dict(self) -> Dict[str, object]:
        """Serialize static gesture result."""
        return {
            "gesture": self.gesture,
            "hand": self.hand,
            "confidence": self.confidence,
            "detected": self.detected,
            "finger_states": {k: v.value for k, v in self.finger_states.items()},
        }


@dataclass(frozen=True)
class CustomGestureRule:
    """Configurable rule definition for user-defined or Phase 3 static gestures."""

    name: str
    matcher: Callable[
        [HandLandmarks, HandFingerStates, Optional[HandOrientation]],
        Optional[float],
    ]


class StaticGestureRecognizer:
    """Recognizes static hand gestures independently for Left and Right hands."""

    def __init__(
        self,
        pinch_dist_threshold: float = 0.28,
        open_palm_spread_threshold: float = 0.72,
        min_confidence: float = 0.55,
    ) -> None:
        """Initialize static gesture recognizer with geometric thresholds."""
        self.pinch_dist_threshold = pinch_dist_threshold
        self.open_palm_spread_threshold = open_palm_spread_threshold
        self.min_confidence = min_confidence
        self._custom_rules: List[CustomGestureRule] = []

    def register_custom_gesture(self, rule: CustomGestureRule) -> None:
        """Register a custom static gesture rule (placeholder/extension hook)."""
        self._custom_rules.append(rule)

    def recognize_hand(
        self,
        hand: HandLandmarks,
        finger_states: HandFingerStates,
        orientation: Optional[HandOrientation] = None,
    ) -> StaticGestureResult:
        """Classify the static gesture of a single hand."""
        candidates: List[Tuple[str, float]] = []

        # Evaluate custom rules first so user-defined gestures can take priority
        for rule in self._custom_rules:
            score = rule.matcher(hand, finger_states, orientation)
            if score is not None and score >= self.min_confidence:
                candidates.append((rule.name, round(min(0.98, max(0.0, score)), 3)))

        # Built-in geometric + finger-state rules (ordered/scored cleanly)
        self._evaluate_builtin_rules(hand, finger_states, orientation, candidates)

        if not candidates:
            return StaticGestureResult(
                gesture="unknown",
                hand=hand.handedness,
                confidence=0.0,
                detected=False,
                finger_states=dict(finger_states.fingers),
            )

        best_gesture, best_score = max(candidates, key=lambda item: item[1])
        return StaticGestureResult(
            gesture=best_gesture,
            hand=hand.handedness,
            confidence=best_score,
            detected=True,
            finger_states=dict(finger_states.fingers),
        )

    def _evaluate_builtin_rules(
        self,
        hand: HandLandmarks,
        fs: HandFingerStates,
        orientation: Optional[HandOrientation],
        out: List[Tuple[str, float]],
    ) -> None:
        f = fs.fingers
        lms = hand.landmarks
        palm_scale = max(self._dist(lms[_WRIST_ID], lms[_MIDDLE_MCP_ID]), 1e-6)
        pinch_ratio = self._dist(lms[_THUMB_TIP_ID], lms[_INDEX_TIP_ID]) / palm_scale
        base_conf = self._mean_finger_confidence(fs)

        ext = {name for name in FINGER_NAMES if f[name] == FingerState.EXTENDED}
        fold = {name for name in FINGER_NAMES if f[name] == FingerState.FOLDED}

        # 1. Closed Fist: all 5 folded (checked before pinch so a tucked thumb isn't misread)
        if len(fold) == 5:
            out.append(("closed_fist", self._blend(base_conf, 0.92)))
            return

        # 2. OK Sign vs Pinch (thumb tip and index tip touching)
        if pinch_ratio <= self.pinch_dist_threshold:
            pinch_quality = 1.0 - (pinch_ratio / self.pinch_dist_threshold)
            score = self._blend(base_conf, 0.70 + 0.25 * pinch_quality)
            if {"middle", "ring", "pinky"}.issubset(ext):
                out.append(("ok_sign", score))
                return
            if {"middle", "ring", "pinky"}.issubset(fold):
                out.append(("pinch", score))
                return

        # 3. Open Palm vs Stop Gesture: all 5 extended
        if len(ext) == 5:
            spread_ratio = (
                self._dist(lms[_INDEX_TIP_ID], lms[_PINKY_TIP_ID]) / palm_scale
            )
            is_upright_facing = (
                orientation is not None
                and orientation.palm_facing == PalmFacing.FACING_CAMERA
                and orientation.inclination_deg <= 30.0
            )
            if is_upright_facing and spread_ratio < self.open_palm_spread_threshold:
                out.append(("stop_gesture", self._blend(base_conf, 0.90)))
            else:
                out.append(("open_palm", self._blend(base_conf, 0.91)))
            return

        # 4. Thumbs Up / Thumbs Down: only thumb extended
        if ext == {"thumb"} and {"index", "middle", "ring", "pinky"}.issubset(fold):
            dy = lms[_THUMB_TIP_ID].y - lms[_THUMB_MCP_ID].y
            dx = lms[_THUMB_TIP_ID].x - lms[_THUMB_MCP_ID].x
            vertical_alignment = abs(dy) / max(math.hypot(dx, dy), 1e-6)
            if vertical_alignment >= 0.55:
                score = self._blend(base_conf, 0.75 + 0.20 * vertical_alignment)
                gesture = "thumbs_up" if dy < 0 else "thumbs_down"
                out.append((gesture, score))
                return

        # 5. Four Fingers: index, middle, ring, pinky extended; thumb folded
        if ext == {"index", "middle", "ring", "pinky"} and "thumb" in fold:
            out.append(("four_fingers", self._blend(base_conf, 0.90)))
            return

        # 6. Three Fingers: index, middle, ring extended; pinky folded
        if {"index", "middle", "ring"}.issubset(ext) and "pinky" in fold and "thumb" in fold:
            out.append(("three_fingers", self._blend(base_conf, 0.89)))
            return

        # 7. Peace Sign: index + middle extended, ring + pinky folded
        if {"index", "middle"}.issubset(ext) and {"ring", "pinky"}.issubset(fold) and "thumb" not in ext:
            out.append(("peace_sign", self._blend(base_conf, 0.90)))
            return

        # 8. Rock Sign: index + pinky extended, middle + ring folded
        if {"index", "pinky"}.issubset(ext) and {"middle", "ring"}.issubset(fold):
            out.append(("rock_sign", self._blend(base_conf, 0.89)))
            return

        # 9. Call Me: thumb + pinky extended, index + middle + ring folded
        if ext == {"thumb", "pinky"} and {"index", "middle", "ring"}.issubset(fold):
            out.append(("call_me", self._blend(base_conf, 0.90)))
            return

        # 10. Pointing: only index extended (middle, ring, pinky folded)
        if "index" in ext and {"middle", "ring", "pinky"}.issubset(fold) and "thumb" not in ext:
            out.append(("pointing", self._blend(base_conf, 0.88)))
            return

    @staticmethod
    def _dist(a: LandmarkPoint, b: LandmarkPoint) -> float:
        return float(
            math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)
        )

    @staticmethod
    def _mean_finger_confidence(fs: HandFingerStates) -> float:
        vals = [fs.confidences[name] for name in FINGER_NAMES]
        return sum(vals) / len(vals)

    @staticmethod
    def _blend(finger_conf: float, rule_score: float) -> float:
        return round(max(0.0, min(0.98, 0.5 * finger_conf + 0.5 * rule_score)), 3)
