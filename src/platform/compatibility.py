"""Cross-device and Windows 10/11 hardware capability probing."""

from __future__ import annotations

import os
import platform
import sys
from typing import Any, Dict

import cv2


def probe_system_capabilities(probe_cameras: bool = False) -> Dict[str, Any]:
    """Inspect OS, Python runtime, CPU, camera, and Windows OS-control readiness."""
    cameras = []
    if probe_cameras:
        for idx in range(3):
            cap = cv2.VideoCapture(idx)
            try:
                if cap.isOpened():
                    cameras.append(idx)
            finally:
                cap.release()

    is_windows = sys.platform == "win32"
    return {
        "os": platform.platform(),
        "platform": sys.platform,
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "opencv_version": cv2.__version__,
        "windows_supported": is_windows,
        "tts_offline_supported": is_windows,
        "cursor_control_supported": is_windows,
        "cameras_detected": cameras if probe_cameras else None,
        "execution_mode": "frozen" if getattr(sys, "frozen", False) else "source",
    }
