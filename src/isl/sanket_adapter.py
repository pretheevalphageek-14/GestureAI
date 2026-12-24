"""75-landmark Holistic extractor and Sanket-compatible shoulder normalization adapter."""

from __future__ import annotations

from collections import deque
from typing import Deque, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import torch

NUM_POSE = 33
NUM_HAND = 21
NUM_LANDMARKS = 75
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
_MIN_SHOULDER_WIDTH = 1e-6


def normalize_sanket_sequence(
    landmarks: np.ndarray,
    mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize (T, 75, 3) landmarks identically to sanket/normalization.py.

    Centers (x, y) on median shoulder midpoint (11, 12) and divides (x, y, z) by
    median shoulder width across frames where both shoulders are detected.
    Missing points (~mask) remain strictly 0.0.
    """
    pts = np.asarray(landmarks, dtype=np.float32)
    msk = np.asarray(mask, dtype=bool)
    if pts.ndim != 3 or pts.shape[1:] != (NUM_LANDMARKS, 3):
        raise ValueError(f"Expected landmarks shape (T, 75, 3), got {pts.shape}.")
    if msk.shape != pts.shape[:2]:
        raise ValueError(f"Expected mask shape {pts.shape[:2]}, got {msk.shape}.")
    if pts.shape[0] == 0:
        raise ValueError("Sequence must contain at least 1 frame.")

    both = msk[:, LEFT_SHOULDER] & msk[:, RIGHT_SHOULDER]
    if not both.any():
        raise ValueError("Cannot normalize: no frame has both shoulders (11, 12) detected.")

    left = pts[both, LEFT_SHOULDER, :2]
    right = pts[both, RIGHT_SHOULDER, :2]
    centre = np.median((left + right) / 2.0, axis=0)
    scale = float(np.median(np.linalg.norm(left - right, axis=1)))
    if scale <= _MIN_SHOULDER_WIDTH:
        raise ValueError(f"Cannot normalize: shoulder width {scale:g} is too small.")

    shifted = pts.copy()
    shifted[..., :2] -= centre
    scaled = (shifted / scale).astype(np.float32, copy=False)
    scaled[~msk] = 0.0
    return scaled, msk.copy()


class SanketHolisticAdapter:
    """Extracts 75 MediaPipe Holistic landmarks and builds normalized Sanket tensors."""

    def __init__(self, max_seq_len: int = 48, min_frames: int = 8) -> None:
        self.max_seq_len = max_seq_len
        self.min_frames = min_frames
        self._buffer: Deque[Tuple[np.ndarray, np.ndarray]] = deque(maxlen=max_seq_len)
        self._holistic: Optional[Any] = None
        self.last_pose_detected: bool = False
        self.last_left_detected: bool = False
        self.last_right_detected: bool = False

    def _ensure_holistic(self) -> None:
        if self._holistic is None:
            self._holistic = mp.solutions.holistic.Holistic(
                static_image_mode=False,
                model_complexity=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

    def close(self) -> None:
        if self._holistic is not None:
            self._holistic.close()
            self._holistic = None

    def reset(self) -> None:
        self._buffer.clear()
        self.last_pose_detected = False
        self.last_left_detected = False
        self.last_right_detected = False

    def extract_frame_landmarks(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extract one (75, 3) float32 array and (75,) bool mask from a BGR frame."""
        self._ensure_holistic()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._holistic.process(rgb)

        pts = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
        mask = np.zeros((NUM_LANDMARKS,), dtype=bool)

        if res.pose_landmarks:
            self.last_pose_detected = True
            for i, lm in enumerate(res.pose_landmarks.landmark[:NUM_POSE]):
                pts[i] = (lm.x, lm.y, lm.z)
                mask[i] = True
        else:
            self.last_pose_detected = False

        if res.left_hand_landmarks:
            self.last_left_detected = True
            for i, lm in enumerate(res.left_hand_landmarks.landmark[:NUM_HAND]):
                pts[NUM_POSE + i] = (lm.x, lm.y, lm.z)
                mask[NUM_POSE + i] = True
        else:
            self.last_left_detected = False

        if res.right_hand_landmarks:
            self.last_right_detected = True
            for i, lm in enumerate(res.right_hand_landmarks.landmark[:NUM_HAND]):
                pts[NUM_POSE + NUM_HAND + i] = (lm.x, lm.y, lm.z)
                mask[NUM_POSE + NUM_HAND + i] = True
        else:
            self.last_right_detected = False

        return pts, mask

    def push_frame_landmarks(self, pts: np.ndarray, mask: np.ndarray) -> None:
        """Append pre-extracted (75, 3) and (75,) mask to the temporal sequence buffer."""
        clean_pts = np.asarray(pts, dtype=np.float32).copy()
        clean_mask = np.asarray(mask, dtype=bool).copy()
        clean_pts[~clean_mask] = 0.0
        self._buffer.append((clean_pts, clean_mask))

    def process_bgr_frame(self, frame_bgr: np.ndarray) -> None:
        """Run MediaPipe Holistic on a BGR frame and append to temporal buffer."""
        pts, mask = self.extract_frame_landmarks(frame_bgr)
        self.push_frame_landmarks(pts, mask)

    def build_model_inputs(
        self, *, normalize: bool = True
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Return (landmarks (1,T,75,3), mask (1,T,75), lengths (1,)) or None if insufficient."""
        if len(self._buffer) < self.min_frames:
            return None
        seq_pts = np.stack([p for p, _ in self._buffer], axis=0)
        seq_mask = np.stack([m for _, m in self._buffer], axis=0)
        if normalize:
            seq_pts, seq_mask = normalize_sanket_sequence(seq_pts, seq_mask)

        t_lm = torch.from_numpy(seq_pts).unsqueeze(0).to(torch.float32)
        t_msk = torch.from_numpy(seq_mask).unsqueeze(0).to(torch.bool)
        t_len = torch.tensor([seq_pts.shape[0]], dtype=torch.int64)
        return t_lm, t_msk, t_len
