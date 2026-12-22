"""Hand orientation, palm normal estimation, and dual-hand spatial analysis.

Note on Monocular Depth Limitations:
    2D measurements (palm center, bounding box, 2D roll angle, inter-hand 2D
    distance) are directly observable from image-space landmarks.
    3D palm orientation (facing_camera vs. facing_away) relies on MediaPipe's
    monocular z-depth estimation, which is inferred from 2D visual cues and
    may degrade under severe self-occlusion or extreme edge-on angles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple

import numpy as np

from src.tracking.landmark_tracker import HandLandmarks, TrackedHandsFrame

_PALM_LANDMARK_IDS = (0, 1, 5, 9, 13, 17)
_WRIST_ID = 0
_INDEX_MCP_ID = 5
_MIDDLE_MCP_ID = 9
_PINKY_MCP_ID = 17

MONOCULAR_DEPTH_LIMITATION = (
    "Palm facing (camera vs. away) is estimated from monocular 3D landmarks "
    "and may lose accuracy under extreme tilt or self-occlusion."
)


class PalmFacing(str, Enum):
    """Estimated palm orientation relative to the camera."""

    FACING_CAMERA = "facing_camera"
    FACING_AWAY = "facing_away"
    SIDEWAYS = "sideways"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class HandOrientation:
    """Orientation and spatial measurements for a single hand."""

    hand: str
    palm_facing: PalmFacing
    palm_normal: Tuple[float, float, float]
    rotation_deg: float
    inclination_deg: float
    finger_direction: str
    palm_center: Tuple[float, float, float]
    hand_center: Tuple[float, float, float]
    bounding_box: Tuple[float, float, float, float]
    palm_scale: float
    movement_vector: Optional[Tuple[float, float, float]] = None
    movement_direction: Optional[str] = None


@dataclass(frozen=True)
class DualHandSpatialAnalysis:
    """Combined orientation and spatial relationship for both hands."""

    left_hand: Optional[HandOrientation]
    right_hand: Optional[HandOrientation]
    inter_hand_distance: Optional[float]
    relative_position: Optional[str]
    limitations_note: str = MONOCULAR_DEPTH_LIMITATION


class OrientationDetector:
    """Estimates hand orientation, palm normal, and dual-hand spatial layout."""

    def __init__(
        self,
        sideways_z_threshold: float = 0.35,
        movement_epsilon: float = 0.015,
    ) -> None:
        """Initialize orientation detector thresholds."""
        self.sideways_z_threshold = sideways_z_threshold
        self.movement_epsilon = movement_epsilon
        self._prev_palm_centers: Dict[str, Tuple[float, float, float]] = {}

    def analyze_frame(
        self, tracked_frame: TrackedHandsFrame, is_mirrored: bool = True
    ) -> DualHandSpatialAnalysis:
        """Analyze orientation and spatial relationships for all hands in a frame."""
        left_orient = (
            self.analyze_hand(tracked_frame.left_hand, is_mirrored=is_mirrored)
            if tracked_frame.left_hand is not None
            else None
        )
        right_orient = (
            self.analyze_hand(tracked_frame.right_hand, is_mirrored=is_mirrored)
            if tracked_frame.right_hand is not None
            else None
        )

        if tracked_frame.left_hand is None:
            self._prev_palm_centers.pop("Left", None)
        if tracked_frame.right_hand is None:
            self._prev_palm_centers.pop("Right", None)

        inter_dist: Optional[float] = None
        rel_pos: Optional[str] = None
        if left_orient is not None and right_orient is not None:
            lx, ly, _ = left_orient.palm_center
            rx, ry, _ = right_orient.palm_center
            inter_dist = round(math.hypot(rx - lx, ry - ly), 4)
            rel_pos = self._classify_relative_position(
                left_orient.palm_center, right_orient.palm_center, is_mirrored
            )

        return DualHandSpatialAnalysis(
            left_hand=left_orient,
            right_hand=right_orient,
            inter_hand_distance=inter_dist,
            relative_position=rel_pos,
        )

    def analyze_hand(
        self, hand: HandLandmarks, is_mirrored: bool = True
    ) -> HandOrientation:
        """Compute orientation and spatial metrics for a single hand."""
        lms = hand.landmarks
        wrist = lms[_WRIST_ID]
        index_mcp = lms[_INDEX_MCP_ID]
        middle_mcp = lms[_MIDDLE_MCP_ID]
        pinky_mcp = lms[_PINKY_MCP_ID]

        # Observable 2D axis from wrist to middle MCP (0 deg = pointing straight up)
        dx = middle_mcp.x - wrist.x
        dy = middle_mcp.y - wrist.y
        palm_scale = float(math.sqrt(dx * dx + dy * dy + (middle_mcp.z - wrist.z) ** 2))
        rotation_deg = round(math.degrees(math.atan2(dx, -dy)), 2)
        inclination_deg = round(abs(rotation_deg), 2)
        finger_dir = self._classify_direction(dx, dy)

        # Observable centers and bounding box
        palm_pts = [lms[i] for i in _PALM_LANDMARK_IDS]
        palm_center = (
            round(sum(p.x for p in palm_pts) / len(palm_pts), 4),
            round(sum(p.y for p in palm_pts) / len(palm_pts), 4),
            round(sum(p.z for p in palm_pts) / len(palm_pts), 4),
        )
        hand_center = (
            round(sum(p.x for p in lms) / len(lms), 4),
            round(sum(p.y for p in lms) / len(lms), 4),
            round(sum(p.z for p in lms) / len(lms), 4),
        )
        xs = [p.x for p in lms]
        ys = [p.y for p in lms]
        bbox = (round(min(xs), 4), round(min(ys), 4), round(max(xs), 4), round(max(ys), 4))

        # Estimated 3D palm normal via cross product (wrist->index_mcp) x (wrist->pinky_mcp)
        normal = self._compute_palm_normal(wrist, index_mcp, pinky_mcp)
        palm_facing = self._classify_palm_facing(
            normal, hand.handedness, is_mirrored=is_mirrored
        )

        # Temporal movement vector relative to previous frame
        prev = self._prev_palm_centers.get(hand.handedness)
        move_vec: Optional[Tuple[float, float, float]] = None
        move_dir: Optional[str] = None
        if prev is not None:
            mdx = palm_center[0] - prev[0]
            mdy = palm_center[1] - prev[1]
            mdz = palm_center[2] - prev[2]
            move_vec = (round(mdx, 4), round(mdy, 4), round(mdz, 4))
            if math.hypot(mdx, mdy) >= self.movement_epsilon:
                move_dir = self._classify_direction(mdx, mdy)
            else:
                move_dir = "stationary"

        self._prev_palm_centers[hand.handedness] = palm_center

        return HandOrientation(
            hand=hand.handedness,
            palm_facing=palm_facing,
            palm_normal=normal,
            rotation_deg=rotation_deg,
            inclination_deg=inclination_deg,
            finger_direction=finger_dir,
            palm_center=palm_center,
            hand_center=hand_center,
            bounding_box=bbox,
            palm_scale=round(palm_scale, 4),
            movement_vector=move_vec,
            movement_direction=move_dir,
        )

    @staticmethod
    def normalize_pose(hand: HandLandmarks) -> np.ndarray:
        """Return (21, 3) landmarks translated to palm center and scaled by palm size."""
        coords = np.array([[p.x, p.y, p.z] for p in hand.landmarks], dtype=np.float64)
        palm_pts = coords[list(_PALM_LANDMARK_IDS)]
        center = palm_pts.mean(axis=0)
        centered = coords - center
        scale = float(np.linalg.norm(coords[_MIDDLE_MCP_ID] - coords[_WRIST_ID]))
        if scale > 1e-6:
            centered /= scale
        return centered

    def reset(self) -> None:
        """Clear stored palm-center history."""
        self._prev_palm_centers.clear()

    @staticmethod
    def _compute_palm_normal(wrist, index_mcp, pinky_mcp) -> Tuple[float, float, float]:
        u = np.array(
            [index_mcp.x - wrist.x, index_mcp.y - wrist.y, index_mcp.z - wrist.z],
            dtype=np.float64,
        )
        v = np.array(
            [pinky_mcp.x - wrist.x, pinky_mcp.y - wrist.y, pinky_mcp.z - wrist.z],
            dtype=np.float64,
        )
        normal = np.cross(u, v)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-6:
            return (0.0, 0.0, 0.0)
        normal /= norm
        return (round(float(normal[0]), 4), round(float(normal[1]), 4), round(float(normal[2]), 4))

    def _classify_palm_facing(
        self,
        normal: Tuple[float, float, float],
        handedness: str,
        is_mirrored: bool,
    ) -> PalmFacing:
        nx, ny, nz = normal
        if nx == 0.0 and ny == 0.0 and nz == 0.0:
            return PalmFacing.UNKNOWN

        # Account for mirror symmetry between Left and Right hands
        sign = 1.0 if handedness == "Left" else -1.0
        if not is_mirrored:
            sign *= -1.0

        oriented_z = nz * sign
        if abs(oriented_z) < self.sideways_z_threshold:
            return PalmFacing.SIDEWAYS
        return (
            PalmFacing.FACING_CAMERA
            if oriented_z < 0.0
            else PalmFacing.FACING_AWAY
        )

    @staticmethod
    def _classify_direction(dx: float, dy: float) -> str:
        if abs(dx) >= abs(dy):
            return "right" if dx >= 0 else "left"
        return "down" if dy >= 0 else "up"

    @staticmethod
    def _classify_relative_position(
        left_center: Tuple[float, float, float],
        right_center: Tuple[float, float, float],
        is_mirrored: bool,
    ) -> str:
        lx, ly, _ = left_center
        rx, ry, _ = right_center
        if abs(lx - rx) < 0.08 and abs(ly - ry) > 0.12:
            return "vertically_stacked"
        # In mirrored view, user's Left hand is normally on the left (lx < rx)
        if is_mirrored:
            return "crossed" if lx > rx else "natural_side_by_side"
        return "crossed" if rx > lx else "natural_side_by_side"
