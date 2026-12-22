"""Rotation-invariant geometric finger state detection engine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from config.settings import FingerDetectionConfig
from src.tracking.landmark_tracker import HandLandmarks, LandmarkPoint, TrackedHandsFrame

FINGER_NAMES: Tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")

# MediaPipe Hands landmark indices: (MCP, PIP, DIP, TIP) for non-thumb fingers
_FINGER_JOINTS: Dict[str, Tuple[int, int, int, int]] = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

_WRIST_ID = 0
_THUMB_CMC_ID = 1
_THUMB_MCP_ID = 2
_THUMB_IP_ID = 3
_THUMB_TIP_ID = 4
_INDEX_MCP_ID = 5
_MIDDLE_MCP_ID = 9


class FingerState(str, Enum):
    """Classification state for an individual finger."""

    EXTENDED = "extended"
    FOLDED = "folded"
    PARTIALLY_EXTENDED = "partially_extended"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class HandFingerStates:
    """Independent finger state classification result for a single hand."""

    hand: str
    hand_index: int
    fingers: Dict[str, FingerState]
    confidences: Dict[str, float]

    def to_dict(self) -> Dict[str, object]:
        """Serialize finger states into a structured dictionary."""
        return {
            "hand": self.hand,
            "fingers": {name: state.value for name, state in self.fingers.items()},
            "confidences": dict(self.confidences),
        }


class FingerStateDetector:
    """Classifies all 5 fingers per hand using rotation-invariant geometry.

    Instead of relying on screen-space Y-coordinate comparisons (which break when
    a hand rotates sideways or upside down), this detector combines:
      1. Joint interior angles (invariant to 2D/3D rotation and scale).
      2. Wrist-relative and palm-normalized distance ratios.
    """

    def __init__(self, config: Optional[FingerDetectionConfig] = None) -> None:
        """Initialize the finger state detector with configurable thresholds."""
        self.config = config or FingerDetectionConfig()

    def detect_frame(self, tracked_frame: TrackedHandsFrame) -> List[HandFingerStates]:
        """Classify finger states independently for all hands in a frame."""
        return [self.detect_hand(hand) for hand in tracked_frame.hands]

    def detect_hand(self, hand: HandLandmarks) -> HandFingerStates:
        """Classify all five fingers for a single hand."""
        landmarks = hand.landmarks
        palm_scale = self._distance(landmarks[_WRIST_ID], landmarks[_MIDDLE_MCP_ID])

        if palm_scale < 1e-6:
            return HandFingerStates(
                hand=hand.handedness,
                hand_index=hand.hand_index,
                fingers={name: FingerState.UNKNOWN for name in FINGER_NAMES},
                confidences={name: 0.0 for name in FINGER_NAMES},
            )

        fingers: Dict[str, FingerState] = {}
        confidences: Dict[str, float] = {}

        thumb_state, thumb_conf = self._classify_thumb(landmarks, palm_scale)
        fingers["thumb"] = thumb_state
        confidences["thumb"] = thumb_conf

        for name, joint_ids in _FINGER_JOINTS.items():
            state, conf = self._classify_finger(landmarks, joint_ids)
            fingers[name] = state
            confidences[name] = conf

        return HandFingerStates(
            hand=hand.handedness,
            hand_index=hand.hand_index,
            fingers=fingers,
            confidences=confidences,
        )

    def _classify_thumb(
        self, landmarks: Sequence[LandmarkPoint], palm_scale: float
    ) -> Tuple[FingerState, float]:
        thumb_ids = (_THUMB_CMC_ID, _THUMB_MCP_ID, _THUMB_IP_ID, _THUMB_TIP_ID)
        if not self._are_landmarks_visible(landmarks, thumb_ids):
            return FingerState.UNKNOWN, 0.0

        ip_angle = self._joint_angle_deg(
            landmarks[_THUMB_MCP_ID],
            landmarks[_THUMB_IP_ID],
            landmarks[_THUMB_TIP_ID],
        )
        tip_to_index_mcp = (
            self._distance(landmarks[_THUMB_TIP_ID], landmarks[_INDEX_MCP_ID])
            / palm_scale
        )

        cfg = self.config
        if (
            ip_angle >= cfg.thumb_extended_angle_deg
            and tip_to_index_mcp >= cfg.thumb_extended_index_dist
        ):
            margin = min(
                (ip_angle - cfg.thumb_extended_angle_deg) / 35.0,
                (tip_to_index_mcp - cfg.thumb_extended_index_dist) / 0.35,
            )
            return FingerState.EXTENDED, self._clamp_confidence(0.65 + 0.30 * margin)

        if (
            ip_angle <= cfg.thumb_folded_angle_deg
            or tip_to_index_mcp <= cfg.thumb_folded_index_dist
        ):
            angle_margin = max(0.0, (cfg.thumb_folded_angle_deg - ip_angle) / 40.0)
            dist_margin = max(
                0.0, (cfg.thumb_folded_index_dist - tip_to_index_mcp) / 0.25
            )
            margin = max(angle_margin, dist_margin)
            return FingerState.FOLDED, self._clamp_confidence(0.65 + 0.30 * margin)

        return FingerState.PARTIALLY_EXTENDED, 0.60

    def _classify_finger(
        self,
        landmarks: Sequence[LandmarkPoint],
        joint_ids: Tuple[int, int, int, int],
    ) -> Tuple[FingerState, float]:
        mcp_id, pip_id, dip_id, tip_id = joint_ids
        if not self._are_landmarks_visible(landmarks, joint_ids):
            return FingerState.UNKNOWN, 0.0

        pip_angle = self._joint_angle_deg(
            landmarks[mcp_id], landmarks[pip_id], landmarks[dip_id]
        )
        dip_angle = self._joint_angle_deg(
            landmarks[pip_id], landmarks[dip_id], landmarks[tip_id]
        )
        avg_angle = 0.65 * pip_angle + 0.35 * dip_angle

        wrist_to_tip = self._distance(landmarks[_WRIST_ID], landmarks[tip_id])
        wrist_to_pip = self._distance(landmarks[_WRIST_ID], landmarks[pip_id])
        tip_pip_ratio = wrist_to_tip / max(wrist_to_pip, 1e-6)

        cfg = self.config
        if (
            avg_angle >= cfg.finger_extended_angle_deg
            and tip_pip_ratio >= cfg.finger_extended_ratio
        ):
            angle_margin = (avg_angle - cfg.finger_extended_angle_deg) / 30.0
            ratio_margin = (tip_pip_ratio - cfg.finger_extended_ratio) / 0.30
            margin = min(angle_margin, ratio_margin)
            return FingerState.EXTENDED, self._clamp_confidence(0.65 + 0.30 * margin)

        if (
            avg_angle <= cfg.finger_folded_angle_deg
            or tip_pip_ratio <= cfg.finger_folded_ratio
        ):
            angle_margin = max(0.0, (cfg.finger_folded_angle_deg - avg_angle) / 45.0)
            ratio_margin = max(0.0, (cfg.finger_folded_ratio - tip_pip_ratio) / 0.25)
            margin = max(angle_margin, ratio_margin)
            return FingerState.FOLDED, self._clamp_confidence(0.65 + 0.30 * margin)

        return FingerState.PARTIALLY_EXTENDED, 0.60

    def _are_landmarks_visible(
        self, landmarks: Sequence[LandmarkPoint], indices: Sequence[int]
    ) -> bool:
        margin = self.config.visibility_margin
        for idx in indices:
            pt = landmarks[idx]
            if not (-margin <= pt.x <= 1.0 + margin and -margin <= pt.y <= 1.0 + margin):
                return False
        return True

    @staticmethod
    def _distance(a: LandmarkPoint, b: LandmarkPoint) -> float:
        return float(
            math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)
        )

    @staticmethod
    def _joint_angle_deg(
        a: LandmarkPoint, b: LandmarkPoint, c: LandmarkPoint
    ) -> float:
        """Compute interior angle (in degrees) at vertex b formed by segments b->a and b->c."""
        v1 = np.array([a.x - b.x, a.y - b.y, a.z - b.z], dtype=np.float64)
        v2 = np.array([c.x - b.x, c.y - b.y, c.z - b.z], dtype=np.float64)
        norm1 = float(np.linalg.norm(v1))
        norm2 = float(np.linalg.norm(v2))
        if norm1 < 1e-6 or norm2 < 1e-6:
            return 0.0
        cos_theta = float(np.dot(v1, v2) / (norm1 * norm2))
        cos_theta = max(-1.0, min(1.0, cos_theta))
        return math.degrees(math.acos(cos_theta))

    @staticmethod
    def _clamp_confidence(value: float) -> float:
        return round(max(0.0, min(0.98, value)), 3)
