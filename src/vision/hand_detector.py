"""Dual-hand detection engine using MediaPipe Hands (Solutions API)."""

import logging
from dataclasses import dataclass
from typing import Any, List, Optional

import cv2
import mediapipe as mp
import numpy as np

from config.settings import HandDetectionConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetectedHand:
    """Raw detection output for a single hand before landmark extraction."""

    hand_index: int
    handedness: str
    confidence: float
    raw_landmarks: Any


class HandDetector:
    """Detects up to two hands simultaneously using MediaPipe Hands."""

    def __init__(self, config: Optional[HandDetectionConfig] = None) -> None:
        """Initialize the MediaPipe Hands detector.

        Args:
            config: Detection configuration. Defaults to HandDetectionConfig().
        """
        self.config = config or HandDetectionConfig()
        self._validate_config(self.config)

        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=self.config.static_image_mode,
            max_num_hands=self.config.max_num_hands,
            model_complexity=self.config.model_complexity,
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )
        self._is_closed = False
        logger.info(
            "HandDetector initialized (max_num_hands=%d, det_conf=%.2f, track_conf=%.2f).",
            self.config.max_num_hands,
            self.config.min_detection_confidence,
            self.config.min_tracking_confidence,
        )

    @staticmethod
    def _validate_config(config: HandDetectionConfig) -> None:
        if not 1 <= config.max_num_hands <= 2:
            raise ValueError("max_num_hands must be 1 or 2 for GestureAI.")
        if not 0.0 <= config.min_detection_confidence <= 1.0:
            raise ValueError("min_detection_confidence must be between 0.0 and 1.0.")
        if not 0.0 <= config.min_tracking_confidence <= 1.0:
            raise ValueError("min_tracking_confidence must be between 0.0 and 1.0.")

    def detect(self, frame_bgr: np.ndarray) -> List[DetectedHand]:
        """Detect hands in a BGR frame and return per-hand results.

        Each detected hand's landmarks are paired strictly with its matching
        handedness classification by index so left and right hand data are
        never mixed.

        Args:
            frame_bgr: Input image in OpenCV BGR format.

        Returns:
            A list of DetectedHand instances (0, 1, or 2 hands).

        Raises:
            RuntimeError: If called after close().
            ValueError: If frame_bgr is empty or invalid.
        """
        if self._is_closed:
            raise RuntimeError("Cannot detect on a closed HandDetector.")
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame_bgr must be a non-empty image.")

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = self._hands.process(frame_rgb)

        if not results.multi_hand_landmarks or not results.multi_handedness:
            return []

        detected_hands: List[DetectedHand] = []
        for idx, (hand_landmarks, handedness_proto) in enumerate(
            zip(results.multi_hand_landmarks, results.multi_handedness)
        ):
            classification = handedness_proto.classification[0]
            detected_hands.append(
                DetectedHand(
                    hand_index=idx,
                    handedness=classification.label,
                    confidence=float(classification.score),
                    raw_landmarks=hand_landmarks,
                )
            )

        return detected_hands

    def close(self) -> None:
        """Release MediaPipe Hands resources safely."""
        if not self._is_closed and self._hands is not None:
            self._hands.close()
            self._is_closed = True
            logger.info("HandDetector closed.")

    def __enter__(self) -> "HandDetector":
        """Enter context manager."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Ensure MediaPipe resources are released on exit."""
        self.close()
