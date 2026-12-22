"""Two-hand combined gesture recognition engine."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional, Tuple

from src.recognition.dynamic_gesture import DynamicGestureResult
from src.recognition.orientation_detector import DualHandSpatialAnalysis, HandOrientation
from src.recognition.static_gesture import StaticGestureResult


@dataclass(frozen=True)
class CombinedGestureResult:
    """Combined recognition output when both hands are present."""

    left_gesture: Optional[str]
    right_gesture: Optional[str]
    name: str
    active_relations: Tuple[str, ...]
    relative_position: Optional[str]
    inter_hand_distance: Optional[float]
    detected: bool
    confidence: float

    def to_dict(self) -> Dict[str, object]:
        """Serialize combined gesture result."""
        return {
            "left_gesture": self.left_gesture,
            "right_gesture": self.right_gesture,
            "name": self.name,
            "active_relations": list(self.active_relations),
            "relative_position": self.relative_position,
            "inter_hand_distance": self.inter_hand_distance,
            "detected": self.detected,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class CustomCombinedRule:
    """Configurable rule for user-defined two-hand combined gestures."""

    name: str
    matcher: Callable[
        [
            StaticGestureResult,
            StaticGestureResult,
            DualHandSpatialAnalysis,
        ],
        Optional[float],
    ]


class TwoHandGestureRecognizer:
    """Recognizes combined static, distance, and relative-motion two-hand gestures."""

    def __init__(
        self,
        close_distance_threshold: float = 0.20,
        far_distance_threshold: float = 0.55,
        distance_delta_threshold: float = 0.05,
        motion_speed_threshold: float = 0.12,
        history_size: int = 8,
    ) -> None:
        """Initialize thresholds and temporal distance history."""
        self.close_distance_threshold = close_distance_threshold
        self.far_distance_threshold = far_distance_threshold
        self.distance_delta_threshold = distance_delta_threshold
        self.motion_speed_threshold = motion_speed_threshold
        self._distance_history: Deque[float] = deque(maxlen=history_size)
        self._was_close: bool = False
        self._custom_rules: List[CustomCombinedRule] = []

    def register_custom_rule(self, rule: CustomCombinedRule) -> None:
        """Register a custom two-hand combined gesture rule."""
        self._custom_rules.append(rule)

    def reset(self) -> None:
        """Clear temporal inter-hand distance history."""
        self._distance_history.clear()
        self._was_close = False

    def recognize(
        self,
        left_static: Optional[StaticGestureResult],
        right_static: Optional[StaticGestureResult],
        spatial: DualHandSpatialAnalysis,
        left_dynamic: Optional[DynamicGestureResult] = None,
        right_dynamic: Optional[DynamicGestureResult] = None,
    ) -> CombinedGestureResult:
        """Evaluate combined two-hand gestures.

        Never invents a combined gesture if either hand is missing.
        """
        if (
            left_static is None
            or right_static is None
            or spatial.left_hand is None
            or spatial.right_hand is None
            or spatial.inter_hand_distance is None
        ):
            self.reset()
            return CombinedGestureResult(
                left_gesture=left_static.gesture if left_static else None,
                right_gesture=right_static.gesture if right_static else None,
                name="none",
                active_relations=(),
                relative_position=None,
                inter_hand_distance=None,
                detected=False,
                confidence=0.0,
            )

        dist = spatial.inter_hand_distance
        self._distance_history.append(dist)

        candidates: List[Tuple[str, float]] = []

        # 1. Custom combined rules
        for rule in self._custom_rules:
            score = rule.matcher(left_static, right_static, spatial)
            if score is not None and score > 0.0:
                candidates.append((rule.name, round(min(0.98, score), 3)))

        # 2. Distance & transition gestures
        self._evaluate_distance_gestures(dist, candidates)

        # 3. Relative movement gestures
        self._evaluate_relative_motion(
            spatial.left_hand,
            spatial.right_hand,
            spatial.relative_position,
            left_dynamic,
            right_dynamic,
            candidates,
        )

        # 4. Matching & different static gesture combinations
        self._evaluate_static_combinations(left_static, right_static, candidates)

        if not candidates:
            return CombinedGestureResult(
                left_gesture=left_static.gesture,
                right_gesture=right_static.gesture,
                name="none",
                active_relations=(),
                relative_position=spatial.relative_position,
                inter_hand_distance=dist,
                detected=False,
                confidence=0.0,
            )

        # Primary gesture: highest score (ties preserve insertion order: custom/motion/static)
        best_name, best_score = max(candidates, key=lambda item: item[1])
        relations = tuple(dict.fromkeys(name for name, _ in candidates))
        return CombinedGestureResult(
            left_gesture=left_static.gesture,
            right_gesture=right_static.gesture,
            name=best_name,
            active_relations=relations,
            relative_position=spatial.relative_position,
            inter_hand_distance=dist,
            detected=True,
            confidence=best_score,
        )

    def _evaluate_distance_gestures(
        self, dist: float, out: List[Tuple[str, float]]
    ) -> None:
        is_close = dist <= self.close_distance_threshold
        is_approaching = False
        is_apart_moving = False

        if len(self._distance_history) >= 3:
            delta = self._distance_history[-1] - self._distance_history[0]
            if delta <= -self.distance_delta_threshold:
                is_approaching = True
                out.append(("hands_approaching", 0.85))
            elif delta >= self.distance_delta_threshold:
                is_apart_moving = True
                out.append(("hands_moving_apart", 0.85))

        step_delta = (
            self._distance_history[-1] - self._distance_history[-2]
            if len(self._distance_history) >= 2
            else 0.0
        )

        if is_close and not self._was_close and (is_approaching or step_delta < 0):
            out.append(("hands_meeting", 0.88))
        elif not is_close and self._was_close and (is_apart_moving or step_delta > 0):
            out.append(("hands_separating", 0.88))

        if is_close:
            out.append(("hands_close_together", 0.82))
        elif dist >= self.far_distance_threshold:
            out.append(("hands_far_apart", 0.82))

        self._was_close = is_close

    def _evaluate_relative_motion(
        self,
        left_orient: HandOrientation,
        right_orient: HandOrientation,
        rel_pos: Optional[str],
        left_dyn: Optional[DynamicGestureResult],
        right_dyn: Optional[DynamicGestureResult],
        out: List[Tuple[str, float]],
    ) -> None:
        if rel_pos == "crossed":
            out.append(("hands_crossing", 0.86))

        if left_dyn is None or right_dyn is None:
            return

        lvx, lvy, _ = left_dyn.velocity
        rvx, rvy, _ = right_dyn.velocity
        lspeed = math.hypot(lvx, lvy)
        rspeed = math.hypot(rvx, rvy)
        thresh = self.motion_speed_threshold

        if lspeed >= thresh and rspeed >= thresh:
            dot = (lvx * rvx + lvy * rvy) / (lspeed * rspeed)
            # Symmetrical: mirrored horizontal velocities (moving inward/outward together)
            if (lvx * rvx < 0) and abs(lvx + rvx) <= 0.35 * max(abs(lvx), abs(rvx)):
                out.append(("symmetrical_movement", 0.86))
            elif dot >= 0.70:
                out.append(("hands_moving_same_direction", 0.85))
            elif dot <= -0.70:
                out.append(("hands_moving_opposite_directions", 0.85))
        elif (lspeed >= thresh) != (rspeed >= thresh):
            out.append(("asymmetrical_movement", 0.80))

    @staticmethod
    def _evaluate_static_combinations(
        left: StaticGestureResult,
        right: StaticGestureResult,
        out: List[Tuple[str, float]],
    ) -> None:
        if not left.detected or not right.detected:
            return

        avg_conf = round(0.5 * (left.confidence + right.confidence), 3)
        lg, rg = left.gesture, right.gesture

        open_set = {"open_palm", "stop_gesture"}
        if lg in open_set and rg in open_set:
            out.append(("both_hands_open", avg_conf))
        elif lg == "closed_fist" and rg == "closed_fist":
            out.append(("both_hands_closed", avg_conf))
        elif lg == "peace_sign" and rg == "peace_sign":
            out.append(("both_peace_signs", avg_conf))
        elif lg == "thumbs_up" and rg == "thumbs_up":
            out.append(("both_thumbs_up", avg_conf))
        elif lg == rg:
            out.append(("matching_hand_gestures", avg_conf))
        elif lg in open_set and rg == "closed_fist":
            out.append(("left_open_right_closed", avg_conf))
        elif lg == "pointing" and rg in open_set:
            out.append(("left_pointing_right_open", avg_conf))
        else:
            out.append(("different_hand_gestures", avg_conf))
