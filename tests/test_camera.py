"""Unit tests for the Camera Engine module."""

import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from config.settings import CameraConfig
from src.camera import (
    Camera,
    CameraDisconnectedError,
    CameraError,
    CameraInitializationError,
)


class TestCamera(unittest.TestCase):
    """Tests for Camera lifecycle, configuration, and error handling."""

    def test_invalid_config_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            Camera(CameraConfig(device_index=-1))
        with self.assertRaises(ValueError):
            Camera(CameraConfig(width=0, height=720))

    @patch("src.camera.camera.cv2.VideoCapture")
    def test_open_and_resolution_configuration(self, mock_vc_cls: MagicMock) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = lambda prop: (
            1280 if prop == cv2.CAP_PROP_FRAME_WIDTH else 720
        )
        mock_vc_cls.return_value = mock_cap

        cam = Camera(CameraConfig(device_index=1, width=1280, height=720, fps=30))
        cam.open()

        mock_vc_cls.assert_called_once_with(1)
        mock_cap.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        mock_cap.set.assert_any_call(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        mock_cap.set.assert_any_call(cv2.CAP_PROP_FPS, 30)
        self.assertTrue(cam.is_opened)
        self.assertEqual(cam.get_resolution(), (1280, 720))

        cam.release()
        mock_cap.release.assert_called_once()
        self.assertFalse(cam.is_opened)

    @patch("src.camera.camera.cv2.VideoCapture")
    def test_initialization_failure_raises_error(self, mock_vc_cls: MagicMock) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False
        mock_vc_cls.return_value = mock_cap

        cam = Camera(CameraConfig(device_index=99))
        with self.assertRaises(CameraInitializationError):
            cam.open()

        mock_cap.release.assert_called_once()
        self.assertFalse(cam.is_opened)

    def test_read_before_open_raises_camera_error(self) -> None:
        cam = Camera()
        with self.assertRaises(CameraError):
            cam.read_frame()

    @patch("src.camera.camera.cv2.VideoCapture")
    def test_read_frame_success_and_mirroring(self, mock_vc_cls: MagicMock) -> None:
        sample_frame = np.array([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8)
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.return_value = 0
        mock_cap.read.return_value = (True, sample_frame)
        mock_vc_cls.return_value = mock_cap

        with Camera(CameraConfig(mirror=True)) as cam:
            frame = cam.read_frame()
            expected = cv2.flip(sample_frame, 1)
            np.testing.assert_array_equal(frame, expected)

        mock_cap.release.assert_called_once()

    @patch("src.camera.camera.cv2.VideoCapture")
    def test_disconnection_releases_camera_and_raises(self, mock_vc_cls: MagicMock) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.return_value = 0
        mock_cap.read.return_value = (False, None)
        mock_vc_cls.return_value = mock_cap

        cam = Camera()
        cam.open()
        with self.assertRaises(CameraDisconnectedError):
            cam.read_frame()

        mock_cap.release.assert_called_once()
        self.assertFalse(cam.is_opened)


if __name__ == "__main__":
    unittest.main()
