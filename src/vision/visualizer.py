"""Real-time OpenCV visualization for dual-hand landmarks and status HUD."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from config.settings import VisualizationConfig
from src.tracking.landmark_tracker import HandLandmarks, TrackedHandsFrame

if TYPE_CHECKING:
    from src.recognition.prediction_smoother import StabilizedGestureOutput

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
        gesture_output: Optional[StabilizedGestureOutput] = None,
        os_status: Optional[str] = None,
    ) -> np.ndarray:
        """Draw hand skeletons, recognition labels, and HUD overlay onto a copy."""
        output = frame_bgr.copy()

        for hand in tracked_frame.hands:
            color = self._color_for_hand(hand.handedness)
            self._draw_hand_skeleton(output, hand, color)
            self._draw_hand_label(output, hand, color, gesture_output)

        self._draw_hud(output, tracked_frame, fps, camera_status, gesture_output, os_status)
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
        gesture_output: Optional[StabilizedGestureOutput] = None,
    ) -> None:
        xs = [pt.pixel_x for pt in hand.landmarks]
        ys = [pt.pixel_y for pt in hand.landmarks]
        label_x = max(10, min(xs))
        label_y = max(30, min(ys) - 12)
        text = f"{hand.handedness} ({hand.confidence:.0%})"

        if gesture_output is not None:
            raw = gesture_output.raw
            summary = raw.left_hand if hand.handedness == "Left" else raw.right_hand
            stab_g = (
                gesture_output.left_gesture
                if hand.handedness == "Left"
                else gesture_output.right_gesture
            )
            if summary is not None and stab_g:
                text = f"{hand.handedness}: {stab_g} [{summary.finger_count}]"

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
        gesture_output: Optional[StabilizedGestureOutput] = None,
        os_status: Optional[str] = None,
    ) -> None:
        height, width = canvas.shape[:2]
        overlay = canvas.copy()
        bar_height = 42
        if gesture_output is not None:
            bar_height += 26
        if os_status is not None:
            bar_height += 26
        cv2.rectangle(overlay, (0, 0), (width, bar_height), (20, 20, 20), -1)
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

        next_y = 54
        if gesture_output is not None:
            comb = gesture_output.combined_gesture
            total_f = gesture_output.raw.combined_finger_count
            sub_text = (
                f"Fingers: {total_f}/10  |  Combined: {comb}  |  "
                f"Latency: {gesture_output.raw.processing_time_ms:.2f} ms"
            )
            cv2.putText(
                canvas,
                sub_text,
                (12, next_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (180, 235, 255),
                1,
                cv2.LINE_AA,
            )
            next_y += 26

        if os_status is not None:
            status_norm = os_status.lower()
            if status_norm == "active":
                os_text = "Gesture OS: ACTIVE  |  [O] Disable  |  [X] Emergency Stop"
                os_color = (80, 230, 120)
            elif status_norm == "emergency_stopped":
                os_text = "Gesture OS: EMERGENCY STOP  |  Press [R] to Reset"
                os_color = (80, 80, 255)
            else:
                os_text = f"Gesture OS: {os_status.upper()}  |  Press [O] to Enable  |  [X] E-Stop"
                os_color = (0, 200, 255)
            cv2.putText(
                canvas,
                os_text,
                (12, next_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                os_color,
                1,
                cv2.LINE_AA,
            )
