"""Reusable webcam capture engine for GestureAI."""

import logging
from typing import Optional, Tuple

import cv2
import numpy as np

from config.settings import CameraConfig

logger = logging.getLogger(__name__)


class CameraError(Exception):
    """Base exception for camera-related failures."""


class CameraInitializationError(CameraError):
    """Raised when the camera cannot be opened or configured."""


class CameraDisconnectedError(CameraError):
    """Raised when an open camera stops delivering frames."""


class Camera:
    """Manages webcam lifecycle, configuration, and safe frame retrieval."""

    def __init__(
        self,
        config: Optional[CameraConfig] = None,
        backend: Optional[int] = None,
    ) -> None:
        """Initialize camera wrapper with configuration.

        Args:
            config: Camera configuration. Defaults to CameraConfig().
            backend: Optional OpenCV capture backend (e.g., cv2.CAP_DSHOW).
        """
        self.config = config or CameraConfig()
        if self.config.device_index < 0:
            raise ValueError("Camera device_index must be non-negative.")
        if self.config.width <= 0 or self.config.height <= 0:
            raise ValueError("Camera width and height must be positive.")

        self._backend = backend
        self._cap: Optional[cv2.VideoCapture] = None
        self._is_open = False

    @property
    def is_opened(self) -> bool:
        """Return True if the camera is currently open and ready."""
        return bool(self._cap is not None and self._cap.isOpened() and self._is_open)

    def open(self) -> None:
        """Open the webcam and apply configured resolution and frame rate.

        Raises:
            CameraInitializationError: If the device cannot be opened.
        """
        if self.is_opened:
            return

        logger.info("Opening camera at index %d...", self.config.device_index)
        cap = (
            cv2.VideoCapture(self.config.device_index, self._backend)
            if self._backend is not None
            else cv2.VideoCapture(self.config.device_index)
        )

        if not cap.isOpened():
            cap.release()
            raise CameraInitializationError(
                f"Failed to open camera at index {self.config.device_index}."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        cap.set(cv2.CAP_PROP_FPS, self.config.fps)

        self._cap = cap
        self._is_open = True

        actual_w, actual_h = self.get_resolution()
        logger.info(
            "Camera %d opened (requested %dx%d, actual %dx%d).",
            self.config.device_index,
            self.config.width,
            self.config.height,
            actual_w,
            actual_h,
        )

    def read_frame(self) -> np.ndarray:
        """Capture and return a single BGR frame from the camera.

        Returns:
            A NumPy array representing the captured BGR image.

        Raises:
            CameraError: If called before the camera is opened.
            CameraDisconnectedError: If frame capture fails unexpectedly.
        """
        if not self.is_opened or self._cap is None:
            raise CameraError("Cannot read frame: camera is not open.")

        success, frame = self._cap.read()
        if not success or frame is None or frame.size == 0:
            logger.error(
                "Camera %d disconnected or failed to return a frame.",
                self.config.device_index,
            )
            self.release()
            raise CameraDisconnectedError(
                f"Camera {self.config.device_index} disconnected during capture."
            )

        if self.config.mirror:
            frame = cv2.flip(frame, 1)

        return frame

    def get_resolution(self) -> Tuple[int, int]:
        """Return the active (width, height) resolution, or configured values if closed."""
        if self._cap is not None and self._cap.isOpened():
            width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if width > 0 and height > 0:
                return width, height
        return self.config.width, self.config.height

    def release(self) -> None:
        """Safely release the underlying OpenCV VideoCapture resource."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("Camera %d released.", self.config.device_index)
        self._is_open = False

    def __enter__(self) -> "Camera":
        """Open camera when entering a context manager."""
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Ensure camera resources are released when exiting a context manager."""
        self.release()
