"""Advanced two-hand spatial, kinematic, and contextual shortcut intelligence."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

from src.tracking.landmark_tracker import HandLandmarks, TrackedHandsFrame


@dataclass(frozen=True)
class TwoHandIntelligenceResult:
    """Detailed dual-hand kinematic and contextual shortcut analysis."""

    both_present: bool
    inter_hand_distance: Optional[float]
    distance_delta: Optional[float]
    relative_layout: str  # "left_right", "crossed", "vertical_stack", "single_or_none"
    motion_relation: str  # "approaching", "separating", "parallel", "steady", "none"
    contextual_shortcut: Optional[str]
    confidence: float


class TwoHandIntelligenceEngine:
    """Analyzes dual-hand relative kinematics and contextual two-hand shortcuts."""

    def __init__(self, zoom_delta_threshold: float = 0.025) -> None:
        self.zoom_delta_threshold = zoom_delta_threshold
        self._prev_distance: Optional[float] = None
        self._prev_centers: Optional[
            Tuple[Tuple[float, float], Tuple[float, float]]
        ] = None

    def reset(self) -> None:
        self._prev_distance = None
        self._prev_centers = None

    @staticmethod
    def _palm_center(hand: HandLandmarks) -> Tuple[float, float]:
        wrist = hand.landmarks[0]
        mid_mcp = hand.landmarks[9]
        return (wrist.x + mid_mcp.x) * 0.5, (wrist.y + mid_mcp.y) * 0.5

    def analyze(
        self,
        tracked_frame: TrackedHandsFrame,
        left_gesture: str = "none",
        right_gesture: str = "none",
    ) -> TwoHandIntelligenceResult:
        """Analyze dual-hand geometry, relative motion, and contextual shortcuts."""
        left = tracked_frame.left_hand
        right = tracked_frame.right_hand
        if left is None or right is None:
            self._prev_distance = None
            self._prev_centers = None
            return TwoHandIntelligenceResult(
                both_present=False,
                inter_hand_distance=None,
                distance_delta=None,
                relative_layout="single_or_none",
                motion_relation="none",
                contextual_shortcut=None,
                confidence=0.0,
            )

        lc = self._palm_center(left)
        rc = self._palm_center(right)
        dist = math.hypot(rc[0] - lc[0], rc[1] - lc[1])
        delta = (dist - self._prev_distance) if self._prev_distance is not None else 0.0

        # Layout classification
        if lc[0] > rc[0] + 0.04:
            layout = "crossed"
        elif abs(lc[1] - rc[1]) > abs(lc[0] - rc[0]) * 1.4:
            layout = "vertical_stack"
        else:
            layout = "left_right"

        # Motion relation
        if delta > self.zoom_delta_threshold:
            motion = "separating"
        elif delta < -self.zoom_delta_threshold:
            motion = "approaching"
        elif self._prev_centers is not None:
            dlx = lc[0] - self._prev_centers[0][0]
            drx = rc[0] - self._prev_centers[1][0]
            motion = "parallel" if (dlx * drx > 0.0004) else "steady"
        else:
            motion = "steady"

        # Contextual two-hand shortcuts
        shortcut: Optional[str] = None
        conf = 0.0
        if left_gesture == "pinch" and right_gesture == "pinch":
            if motion == "separating":
                shortcut = "two_hand_zoom_in"
                conf = 0.86
            elif motion == "approaching":
                shortcut = "two_hand_zoom_out"
                conf = 0.86
        elif left_gesture == "open_palm" and right_gesture == "open_palm" and layout == "crossed":
            shortcut = "two_hand_os_pause"
            conf = 0.82
        elif left_gesture == "pointing" and right_gesture == "pointing" and dist < 0.25:
            shortcut = "two_hand_frame_capture"
            conf = 0.80

        self._prev_distance = dist
        self._prev_centers = (lc, rc)

        return TwoHandIntelligenceResult(
            both_present=True,
            inter_hand_distance=round(dist, 4),
            distance_delta=round(delta, 4),
            relative_layout=layout,
            motion_relation=motion,
            contextual_shortcut=shortcut,
            confidence=conf,
        )
