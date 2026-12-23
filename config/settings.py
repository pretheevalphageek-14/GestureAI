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
class FingerDetectionConfig:
    """Thresholds for rotation-invariant geometric finger state detection."""

    # Non-thumb finger PIP joint angle thresholds (degrees; 180 = straight)
    finger_extended_angle_deg: float = 150.0
    finger_folded_angle_deg: float = 110.0

    # Non-thumb wrist-to-tip / wrist-to-PIP distance ratio thresholds
    finger_extended_ratio: float = 1.08
    finger_folded_ratio: float = 0.98

    # Thumb IP joint angle thresholds (degrees)
    thumb_extended_angle_deg: float = 145.0
    thumb_folded_angle_deg: float = 120.0

    # Thumb tip-to-index-MCP distance normalized by palm scale (wrist->middle_mcp)
    thumb_extended_index_dist: float = 0.55
    thumb_folded_index_dist: float = 0.38

    # Bounds margin for detecting clipped/partially visible fingers
    visibility_margin: float = 0.05


@dataclass(frozen=True)
class FingerCountingConfig:
    """Configuration for dual-hand intelligent finger counting."""

    # Policy for FingerState.PARTIALLY_EXTENDED: "exclude" or "include"
    partial_finger_policy: str = "exclude"
    # Sliding-window size (frames) per hand for movement stability (1 = no smoothing)
    smoothing_window: int = 3


@dataclass(frozen=True)
class DynamicGestureConfig:
    """Configuration for temporal sliding-window dynamic gesture recognition."""

    window_size: int = 20
    min_samples: int = 6
    smoothing_alpha: float = 0.45
    swipe_min_displacement: float = 0.18
    swipe_min_velocity: float = 0.40
    swipe_straightness_ratio: float = 0.85
    wave_min_reversals: int = 2
    wave_min_amplitude: float = 0.07
    circle_min_angle_rad: float = 4.5
    approach_scale_ratio: float = 0.25
    hold_max_displacement: float = 0.025
    hold_min_duration_sec: float = 0.40
    pinch_threshold: float = 0.28
    cooldown_sec: float = 0.55
    max_missing_frames: int = 5


@dataclass(frozen=True)
class SmoothingConfig:
    """Configuration for temporal prediction smoothing and event stabilization."""

    static_window_size: int = 5
    static_confirm_count: int = 3
    static_min_confidence: float = 0.60
    dynamic_min_confidence: float = 0.70
    combined_window_size: int = 4
    combined_confirm_count: int = 2
    combined_min_confidence: float = 0.65
    event_cooldown_sec: float = 0.35


@dataclass(frozen=True)
class StudioConfig:
    """Configuration for Phase 3 Custom Gesture Studio storage and defaults."""

    datasets_dir: str = "datasets"
    models_dir: str = "models"
    db_path: str = "datasets/gestureai_studio.db"


@dataclass(frozen=True)
class GestureOSConfig:
    """Configuration for Phase 4 Gesture OS Core dispatcher and safety."""

    enabled_on_startup: bool = False
    default_cooldown_sec: float = 0.25
    default_debounce_sec: float = 0.05
    default_min_confidence: float = 0.65
    max_history: int = 100


@dataclass(frozen=True)
class ISLConfig:
    """Configuration for Phase 5 Indian Sign Language (ISL) engine."""

    min_confidence: float = 0.65
    sequence_length: int = 16
    smoothing_window: int = 4
    datasets_dir: str = "datasets/isl"
    models_dir: str = "models/isl"
    db_path: str = "datasets/isl/isl_studio.db"


@dataclass(frozen=True)
class AppConfig:
    """Top-level application metadata and runtime settings."""

    app_name: str = "GestureAI"
    version: str = "1.0.0"
    log_level: str = "INFO"
    camera: CameraConfig = field(default_factory=CameraConfig)
    hand_detection: HandDetectionConfig = field(default_factory=HandDetectionConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    finger_detection: FingerDetectionConfig = field(default_factory=FingerDetectionConfig)
    finger_counting: FingerCountingConfig = field(default_factory=FingerCountingConfig)
    dynamic_gesture: DynamicGestureConfig = field(default_factory=DynamicGestureConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    studio: StudioConfig = field(default_factory=StudioConfig)
    gesture_os: GestureOSConfig = field(default_factory=GestureOSConfig)
    isl: ISLConfig = field(default_factory=ISLConfig)


def build_runtime_config() -> AppConfig:
    """Build AppConfig with paths resolved for dev or packaged Windows installs."""
    from src.platform.paths import get_runtime_paths

    paths = get_runtime_paths()
    return AppConfig(
        studio=StudioConfig(
            datasets_dir=str(paths.datasets_dir),
            models_dir=str(paths.models_dir),
            db_path=str(paths.studio_db_path),
        ),
        isl=ISLConfig(
            datasets_dir=str(paths.isl_datasets_dir),
            models_dir=str(paths.isl_models_dir),
            db_path=str(paths.isl_db_path),
        ),
    )


DEFAULT_CONFIG = AppConfig()
