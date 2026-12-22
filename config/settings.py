"""Centralized configuration settings for GestureAI."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CameraConfig:
    """Configuration parameters for webcam capture."""

    device_index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    mirror: bool = True


@dataclass(frozen=True)
class HandDetectionConfig:
    """Configuration parameters for MediaPipe Hands dual-hand detection."""

    static_image_mode: bool = False
    max_num_hands: int = 2
    model_complexity: int = 1
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.5


@dataclass(frozen=True)
class VisualizationConfig:
    """Configuration parameters for real-time OpenCV visualization."""

    window_name: str = "GestureAI - Dual-Hand Vision Engine"
    left_hand_color: tuple[int, int, int] = (255, 190, 0)    # BGR: Cyan-Blue
    right_hand_color: tuple[int, int, int] = (80, 220, 80)   # BGR: Emerald Green
    landmark_radius: int = 4
    connection_thickness: int = 2


@dataclass(frozen=True)
class AppConfig:
    """Top-level application metadata and runtime settings."""

    app_name: str = "GestureAI"
    version: str = "0.1.0-phase1"
    log_level: str = "INFO"
    camera: CameraConfig = field(default_factory=CameraConfig)
    hand_detection: HandDetectionConfig = field(default_factory=HandDetectionConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)


DEFAULT_CONFIG = AppConfig()
