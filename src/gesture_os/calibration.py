"""Hand/screen calibration and user profile personalization manager."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from src.gesture_os.click_controller import ClickConfig, ClickController
from src.gesture_os.scroll_controller import ScrollConfig, ScrollController
from src.gesture_os.virtual_mouse import VirtualMouse, VirtualMouseConfig
from src.tracking.landmark_tracker import HandLandmarks


@dataclass(frozen=True)
class UserProfile:
    """Persistent personalization profile for Gesture OS controllers."""

    profile_name: str
    active_hand: str = "Right"
    x_min: float = 0.15
    y_min: float = 0.15
    x_max: float = 0.85
    y_max: float = 0.85
    cursor_sensitivity: float = 1.0
    cursor_smoothing: float = 0.35
    cursor_acceleration: float = 0.5
    pinch_threshold: float = 0.28
    scroll_speed: float = 1200.0
    updated_at: str = ""

    def to_mouse_config(self) -> VirtualMouseConfig:
        return VirtualMouseConfig(
            active_hand=self.active_hand,
            x_min=self.x_min,
            x_max=self.x_max,
            y_min=self.y_min,
            y_max=self.y_max,
            smoothing_alpha=self.cursor_smoothing,
            sensitivity=self.cursor_sensitivity,
            acceleration_gain=self.cursor_acceleration,
        )

    def to_click_config(self) -> ClickConfig:
        return ClickConfig(
            active_hand=self.active_hand,
            pinch_threshold=self.pinch_threshold,
        )

    def to_scroll_config(self) -> ScrollConfig:
        return ScrollConfig(
            active_hand=self.active_hand,
            scroll_speed=self.scroll_speed,
        )


class CalibrationManager:
    """Runs hand/screen calibration and saves/loads personalized UserProfiles."""

    def __init__(self, profiles_dir: str = "config/profiles") -> None:
        self.profiles_dir = Path(profiles_dir)
        self.profiles_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def calibrate_screen_bounds(
        top_left: Tuple[float, float],
        bottom_right: Tuple[float, float],
        margin: float = 0.02,
    ) -> Tuple[float, float, float, float]:
        """Compute validated (x_min, y_min, x_max, y_max) from two corner samples."""
        x1, y1 = top_left
        x2, y2 = bottom_right
        x_min = max(0.0, min(x1, x2) - margin)
        y_min = max(0.0, min(y1, y2) - margin)
        x_max = min(1.0, max(x1, x2) + margin)
        y_max = min(1.0, max(y1, y2) + margin)
        if (x_max - x_min) < 0.15 or (y_max - y_min) < 0.15:
            raise ValueError("Calibrated screen region is too small (span < 0.15).")
        return (
            round(x_min, 4),
            round(y_min, 4),
            round(x_max, 4),
            round(y_max, 4),
        )

    @staticmethod
    def calibrate_pinch_threshold(
        pinch_samples: Sequence[HandLandmarks],
        open_samples: Sequence[HandLandmarks],
    ) -> float:
        """Estimate personalized pinch threshold halfway between pinched & open poses."""
        if not pinch_samples or not open_samples:
            raise ValueError("Both pinch_samples and open_samples are required.")

        def _ratios(samples: Sequence[HandLandmarks]) -> List[float]:
            out = []
            for h in samples:
                lms = h.landmarks
                scale = max(
                    math.hypot(lms[9].x - lms[0].x, lms[9].y - lms[0].y), 1e-6
                )
                dist = math.hypot(lms[4].x - lms[8].x, lms[4].y - lms[8].y)
                out.append(dist / scale)
            return out

        mean_pinch = sum(_ratios(pinch_samples)) / len(pinch_samples)
        mean_open = sum(_ratios(open_samples)) / len(open_samples)
        if mean_open <= mean_pinch:
            raise ValueError("Open hand samples must have larger pinch ratio than pinched samples.")
        threshold = 0.5 * (mean_pinch + mean_open)
        return round(max(0.15, min(0.55, threshold)), 3)

    def save_profile(self, profile: UserProfile) -> Path:
        """Persist a UserProfile to JSON."""
        clean = profile.profile_name.strip()
        if not clean:
            raise ValueError("profile_name cannot be empty.")
        stamped = UserProfile(
            profile_name=clean,
            active_hand=profile.active_hand,
            x_min=profile.x_min,
            y_min=profile.y_min,
            x_max=profile.x_max,
            y_max=profile.y_max,
            cursor_sensitivity=profile.cursor_sensitivity,
            cursor_smoothing=profile.cursor_smoothing,
            cursor_acceleration=profile.cursor_acceleration,
            pinch_threshold=profile.pinch_threshold,
            scroll_speed=profile.scroll_speed,
            updated_at=datetime.now(timezone.utc).isoformat(),
        )
        path = self.profiles_dir / f"{clean.replace(' ', '_')}.json"
        path.write_text(json.dumps(asdict(stamped), indent=2), encoding="utf-8")
        return path

    def load_profile(self, profile_name: str) -> UserProfile:
        """Load a saved UserProfile by name."""
        path = self.profiles_dir / f"{profile_name.strip().replace(' ', '_')}.json"
        if not path.exists():
            raise FileNotFoundError(f"Profile '{profile_name}' not found at {path}.")
        data = json.loads(path.read_text(encoding="utf-8"))
        return UserProfile(**data)

    def list_profiles(self) -> List[str]:
        """List available saved profile names."""
        return sorted(p.stem for p in self.profiles_dir.glob("*.json"))

    @staticmethod
    def apply_profile(
        profile: UserProfile,
        virtual_mouse: Optional[VirtualMouse] = None,
        click_controller: Optional[ClickController] = None,
        scroll_controller: Optional[ScrollController] = None,
    ) -> None:
        """Apply a UserProfile's settings to live Gesture OS controllers."""
        if virtual_mouse is not None:
            virtual_mouse.config = profile.to_mouse_config()
            virtual_mouse.reset()
        if click_controller is not None:
            click_controller.config = profile.to_click_config()
            click_controller.reset()
        if scroll_controller is not None:
            scroll_controller.config = profile.to_scroll_config()
            scroll_controller.reset()
