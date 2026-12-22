"""Hand landmark extraction and per-hand structured tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, List, Optional, Sequence, Tuple

if TYPE_CHECKING:
    from src.vision.hand_detector import DetectedHand

LANDMARKS_PER_HAND = 21


@dataclass(frozen=True)
class LandmarkPoint:
    """Single hand landmark with normalized 3D and 2D pixel coordinates."""

    landmark_id: int
    x: float
    y: float
    z: float
    pixel_x: int
    pixel_y: int

    @property
    def normalized(self) -> Tuple[float, float, float]:
        """Return normalized (x, y, z) coordinates."""
        return (self.x, self.y, self.z)

    @property
    def pixel(self) -> Tuple[int, int]:
        """Return integer (pixel_x, pixel_y) coordinates."""
        return (self.pixel_x, self.pixel_y)


@dataclass(frozen=True)
class HandLandmarks:
    """Structured 21-landmark representation for a single detected hand.

    Note:
        `handedness` comes from MediaPipe's handedness classifier ("Left" or
        "Right"), which assumes a horizontally mirrored (selfie-view) image.
        If `CameraConfig.mirror` is False, Left/Right labels will appear
        swapped relative to the user's physical hands.
    """

    hand_index: int
    handedness: str
    confidence: float
    landmarks: Tuple[LandmarkPoint, ...]
    raw_landmarks: Any = None

    def get_landmark(self, landmark_id: int) -> LandmarkPoint:
        """Return the LandmarkPoint for a given landmark ID (0..20)."""
        if not 0 <= landmark_id < len(self.landmarks):
            raise IndexError(f"Landmark ID {landmark_id} out of range (0..20).")
        return self.landmarks[landmark_id]


@dataclass(frozen=True)
class TrackedHandsFrame:
    """Container for all hands tracked in a single video frame."""

    hands: Tuple[HandLandmarks, ...]

    @property
    def total_landmarks(self) -> int:
        """Return total number of tracked landmarks across all hands (0, 21, or 42)."""
        return sum(len(hand.landmarks) for hand in self.hands)

    @property
    def left_hand(self) -> Optional[HandLandmarks]:
        """Return the hand classified as 'Left' by MediaPipe, if present."""
        return self._find_by_handedness("Left")

    @property
    def right_hand(self) -> Optional[HandLandmarks]:
        """Return the hand classified as 'Right' by MediaPipe, if present."""
        return self._find_by_handedness("Right")

    def _find_by_handedness(self, label: str) -> Optional[HandLandmarks]:
        for hand in self.hands:
            if hand.handedness == label:
                return hand
        return None


class LandmarkTracker:
    """Extracts 21 normalized + pixel landmarks per hand independently."""

    def extract(
        self,
        detected_hands: Sequence[DetectedHand],
        frame_width: int,
        frame_height: int,
    ) -> TrackedHandsFrame:
        """Convert raw MediaPipe detections into structured per-hand landmarks.

        Args:
            detected_hands: Output from HandDetector.detect().
            frame_width: Width of the source frame in pixels.
            frame_height: Height of the source frame in pixels.

        Returns:
            TrackedHandsFrame containing 0, 1, or 2 independent HandLandmarks.
        """
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("frame_width and frame_height must be positive.")

        tracked_hands: List[HandLandmarks] = []
        for hand in detected_hands:
            points = self._extract_hand_points(
                hand.raw_landmarks.landmark, frame_width, frame_height
            )
            tracked_hands.append(
                HandLandmarks(
                    hand_index=hand.hand_index,
                    handedness=hand.handedness,
                    confidence=hand.confidence,
                    landmarks=tuple(points),
                    raw_landmarks=hand.raw_landmarks,
                )
            )

        return TrackedHandsFrame(hands=tuple(tracked_hands))

    @staticmethod
    def _extract_hand_points(
        raw_points: Sequence[Any], frame_width: int, frame_height: int
    ) -> List[LandmarkPoint]:
        if len(raw_points) != LANDMARKS_PER_HAND:
            raise ValueError(
                f"Expected {LANDMARKS_PER_HAND} landmarks per hand, got {len(raw_points)}."
            )

        points: List[LandmarkPoint] = []
        for lm_id, lm in enumerate(raw_points):
            px = max(0, min(frame_width - 1, int(lm.x * frame_width)))
            py = max(0, min(frame_height - 1, int(lm.y * frame_height)))
            points.append(
                LandmarkPoint(
                    landmark_id=lm_id,
                    x=float(lm.x),
                    y=float(lm.y),
                    z=float(lm.z),
                    pixel_x=px,
                    pixel_y=py,
                )
            )
        return points
