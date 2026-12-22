"""Real-time OpenCV visualization for dual-hand landmarks and status HUD."""

from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from config.settings import VisualizationConfig
from src.tracking.landmark_tracker import HandLandmarks, TrackedHandsFrame

HAND_CONNECTIONS = tuple(mp.solutions.hands.HAND_CONNECTIONS)


class HandVisualizer:
    """Renders dual-hand skeletons, labels, confidence, FPS, and camera status."""

    def __init__(self, config: Optional[VisualizationConfig] = None) -> None:
        """Initialize visualizer with color and drawing configuration."""
        self.config = config or VisualizationConfig()

    def render(
        self,
        frame_bgr: np.ndarray,
        tracked_frame: TrackedHandsFrame,
        fps: float,
        camera_status: str = "CONNECTED",
    ) -> np.ndarray:
        """Draw hand skeletons and HUD overlay onto a copy of the frame.

        Args:
            frame_bgr: Input BGR frame.
            tracked_frame: Extracted landmarks for 0, 1, or 2 hands.
            fps: Current smoothed FPS value.
            camera_status: Human-readable camera status string.

        Returns:
            Annotated BGR image ready for display.
        """
        output = frame_bgr.copy()

        for hand in tracked_frame.hands:
            color = self._color_for_hand(hand.handedness)
            self._draw_hand_skeleton(output, hand, color)
            self._draw_hand_label(output, hand, color)

        self._draw_hud(output, tracked_frame, fps, camera_status)
        return output

    def _color_for_hand(self, handedness: str) -> Tuple[int, int, int]:
        if handedness == "Left":
            return self.config.left_hand_color
        if handedness == "Right":
            return self.config.right_hand_color
        return (200, 200, 200)

    def _draw_hand_skeleton(
        self,
        canvas: np.ndarray,
        hand: HandLandmarks,
        color: Tuple[int, int, int],
    ) -> None:
        points = hand.landmarks
        for start_idx, end_idx in HAND_CONNECTIONS:
            p1 = points[start_idx].pixel
            p2 = points[end_idx].pixel
            cv2.line(
                canvas,
                p1,
                p2,
                color,
                self.config.connection_thickness,
                cv2.LINE_AA,
            )

        for pt in points:
            cv2.circle(
                canvas,
                pt.pixel,
                self.config.landmark_radius,
                (255, 255, 255),
                -1,
                cv2.LINE_AA,
            )
            cv2.circle(
                canvas,
                pt.pixel,
                self.config.landmark_radius + 1,
                color,
                1,
                cv2.LINE_AA,
            )

    @staticmethod
    def _draw_hand_label(
        canvas: np.ndarray,
        hand: HandLandmarks,
        color: Tuple[int, int, int],
    ) -> None:
        xs = [pt.pixel_x for pt in hand.landmarks]
        ys = [pt.pixel_y for pt in hand.landmarks]
        label_x = max(10, min(xs))
        label_y = max(30, min(ys) - 12)
        text = f"{hand.handedness} ({hand.confidence:.0%})"

        cv2.putText(
            canvas,
            text,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            text,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_hud(
        canvas: np.ndarray,
        tracked_frame: TrackedHandsFrame,
        fps: float,
        camera_status: str,
    ) -> None:
        height, width = canvas.shape[:2]
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (width, 42), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0, canvas)

        hud_text = (
            f"FPS: {fps:5.1f}  |  Camera: {camera_status}  |  "
            f"Hands: {len(tracked_frame.hands)}/2  |  "
            f"Landmarks: {tracked_frame.total_landmarks}/42  |  [Q/ESC] Quit"
        )
        cv2.putText(
            canvas,
            hud_text,
            (12, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
