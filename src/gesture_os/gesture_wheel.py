"""Futuristic radial Gesture Wheel state machine, configuration, and safe action runner."""

from __future__ import annotations

import ctypes
import json
import logging
import math
import os
import subprocess
import sys
import webbrowser
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.gesture_os.mode_manager import InteractionMode, InteractionModeManager
from src.gesture_os.os_core import GestureOSDispatcher, OSExecutionState
from src.recognition.prediction_smoother import StabilizedGestureOutput
from src.tracking.landmark_tracker import TrackedHandsFrame

logger = logging.getLogger(__name__)

# Allowlisted action schemes/targets (no arbitrary shell execution).
ALLOWED_WINDOWS_SETTINGS_URIS: Dict[str, str] = {
    "settings_display": "ms-settings:display",
    "settings_sound": "ms-settings:sound",
    "settings_wifi": "ms-settings:network-wifi",
    "settings_bluetooth": "ms-settings:bluetooth",
    "settings_system": "ms-settings:",
}

ALLOWED_APP_TARGETS: Dict[str, str] = {
    "open_browser": "https://www.google.com",
    "open_explorer": "explorer",
    "open_music": "mswindowsmusic:",
    "open_search": "search-ms:",
    "open_settings": "ms-settings:",
    "open_tools": "control",
}

ALLOWED_BUILTIN_ACTIONS = frozenset(
    {
        *ALLOWED_WINDOWS_SETTINGS_URIS.keys(),
        *ALLOWED_APP_TARGETS.keys(),
        "lock_workstation",
        "media_play_pause",
        "media_next",
        "media_previous",
        "volume_mute",
        "browser_next_tab",
        "browser_prev_tab",
        "browser_new_tab",
        "browser_close_tab",
        "switch_mode_air_drawing",
        "switch_mode_presentation",
        "switch_mode_air_dial",
        "switch_mode_two_hand_zoom",
    }
)


@dataclass
class WheelSectorItem:
    """One configurable sector or outer-ring shortcut bubble on the Gesture Wheel."""

    id: str
    label: str
    icon: str
    action: str
    ring: str = "main"  # "main" or "outer"
    sector_index: int = 0
    color: str = "#38BDF8"
    gesture: str = "pinch"
    enabled: bool = True
    requires_confirmation: bool = False


@dataclass
class GestureWheelConfig:
    """Persistent configuration for the Gesture Wheel."""

    controlling_hand: str = "Right"
    open_gesture: str = "open_palm"
    close_gesture: str = "closed_fist"
    select_gesture: str = "pinch"
    open_hold_sec: float = 0.8
    idle_timeout_sec: float = 5.0
    dead_zone: float = 0.18
    sensitivity: float = 1.0
    smoothing_alpha: float = 0.35
    pinch_threshold: float = 0.28
    lock_confirmation_timeout_sec: float = 6.0
    main_ring: List[WheelSectorItem] = field(default_factory=list)
    outer_ring: List[WheelSectorItem] = field(default_factory=list)

    @classmethod
    def default(cls) -> "GestureWheelConfig":
        return cls(
            main_ring=[
                WheelSectorItem("sector_browser", "Browser", "globe", "open_browser", "main", 0, "#38BDF8"),
                WheelSectorItem("sector_explorer", "File Explorer", "folder", "open_explorer", "main", 1, "#818CF8"),
                WheelSectorItem("sector_music", "Music", "music", "open_music", "main", 2, "#A855F7"),
                WheelSectorItem("sector_search", "Search", "search", "open_search", "main", 3, "#22D3EE"),
                WheelSectorItem("sector_settings", "Settings", "settings", "open_settings", "main", 4, "#94A3B8"),
                WheelSectorItem("sector_tools", "Tools", "wrench", "open_tools", "main", 5, "#60A5FA"),
            ],
            outer_ring=[
                WheelSectorItem("bubble_display", "Display", "monitor", "settings_display", "outer", 0, "#38BDF8"),
                WheelSectorItem("bubble_sound", "Sound", "volume", "settings_sound", "outer", 1, "#38BDF8"),
                WheelSectorItem("bubble_wifi", "Wi-Fi", "wifi", "settings_wifi", "outer", 2, "#38BDF8"),
                WheelSectorItem("bubble_bluetooth", "Bluetooth", "bluetooth", "settings_bluetooth", "outer", 3, "#38BDF8"),
                WheelSectorItem(
                    "bubble_lock",
                    "Lock",
                    "lock",
                    "lock_workstation",
                    "outer",
                    4,
                    "#F43F5E",
                    requires_confirmation=True,
                ),
                WheelSectorItem("bubble_system", "System", "sliders", "settings_system", "outer", 5, "#38BDF8"),
            ],
        )


def validate_wheel_config(cfg: GestureWheelConfig) -> None:
    """Validate GestureWheelConfig and reject unsafe actions or invalid parameters."""
    if cfg.controlling_hand not in ("Left", "Right"):
        raise ValueError("controlling_hand must be 'Left' or 'Right'.")
    if not (0.2 <= cfg.open_hold_sec <= 3.0):
        raise ValueError("open_hold_sec must be between 0.2 and 3.0 seconds.")
    if not (1.0 <= cfg.idle_timeout_sec <= 30.0):
        raise ValueError("idle_timeout_sec must be between 1.0 and 30.0 seconds.")
    if not (0.05 <= cfg.dead_zone <= 0.6):
        raise ValueError("dead_zone must be between 0.05 and 0.6.")
    if not (0.2 <= cfg.sensitivity <= 3.0):
        raise ValueError("sensitivity must be between 0.2 and 3.0.")
    if not (0.05 <= cfg.smoothing_alpha <= 1.0):
        raise ValueError("smoothing_alpha must be between 0.05 and 1.0.")
    if len(cfg.main_ring) == 0:
        raise ValueError("main_ring must contain at least 1 sector.")

    seen_ids = set()
    for item in [*cfg.main_ring, *cfg.outer_ring]:
        if not item.id.strip() or not item.label.strip():
            raise ValueError("Wheel items must have non-empty id and label.")
        if item.id in seen_ids:
            raise ValueError(f"Duplicate wheel item id '{item.id}'.")
        seen_ids.add(item.id)
        if item.action not in ALLOWED_BUILTIN_ACTIONS:
            raise ValueError(f"Unsafe or unsupported wheel action '{item.action}'.")
        if item.action == "lock_workstation" and not item.requires_confirmation:
            raise ValueError("Lock workstation action must always require confirmation.")


def load_wheel_config(path: Path) -> GestureWheelConfig:
    """Load wheel configuration from JSON, falling back to validated defaults."""
    if not path.exists():
        cfg = GestureWheelConfig.default()
        save_wheel_config(cfg, path)
        return cfg
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        cfg = GestureWheelConfig(
            controlling_hand=raw.get("controlling_hand", "Right"),
            open_gesture=raw.get("open_gesture", "open_palm"),
            close_gesture=raw.get("close_gesture", "closed_fist"),
            select_gesture=raw.get("select_gesture", "pinch"),
            open_hold_sec=float(raw.get("open_hold_sec", 0.8)),
            idle_timeout_sec=float(raw.get("idle_timeout_sec", 5.0)),
            dead_zone=float(raw.get("dead_zone", 0.18)),
            sensitivity=float(raw.get("sensitivity", 1.0)),
            smoothing_alpha=float(raw.get("smoothing_alpha", 0.35)),
            pinch_threshold=float(raw.get("pinch_threshold", 0.28)),
            lock_confirmation_timeout_sec=float(raw.get("lock_confirmation_timeout_sec", 6.0)),
            main_ring=[WheelSectorItem(**item) for item in raw.get("main_ring", [])],
            outer_ring=[WheelSectorItem(**item) for item in raw.get("outer_ring", [])],
        )
        validate_wheel_config(cfg)
        return cfg
    except Exception as exc:
        logger.warning("Invalid wheel config at %s (%s); using defaults.", path, exc)
        return GestureWheelConfig.default()


def save_wheel_config(cfg: GestureWheelConfig, path: Path) -> None:
    """Validate and persist wheel configuration locally."""
    validate_wheel_config(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")


class WindowsWheelActionExecutor:
    """Executes allowlisted Windows URI schemes, app launches, and lock with confirmation."""

    def execute(self, action: str) -> Tuple[bool, str]:
        if action not in ALLOWED_BUILTIN_ACTIONS:
            return False, f"Blocked unallowlisted action '{action}'."

        if action == "lock_workstation":
            if sys.platform == "win32":
                ok = bool(ctypes.windll.user32.LockWorkStation())
                return ok, "Workstation locked." if ok else "LockWorkStation failed."
            return False, "LockWorkStation is only supported on Windows."

        if action in ALLOWED_WINDOWS_SETTINGS_URIS:
            uri = ALLOWED_WINDOWS_SETTINGS_URIS[action]
            return self._open_uri(uri)

        if action in ALLOWED_APP_TARGETS:
            target = ALLOWED_APP_TARGETS[action]
            if target.startswith("https://"):
                webbrowser.open(target)
                return True, f"Opened browser: {target}"
            if target == "explorer":
                if sys.platform == "win32":
                    subprocess.Popen(["explorer.exe"])
                    return True, "Opened File Explorer."
                return False, "Explorer only supported on Windows."
            if target == "control":
                if sys.platform == "win32":
                    subprocess.Popen(["control.exe"])
                    return True, "Opened Control Panel."
                return False, "Control Panel only supported on Windows."
            return self._open_uri(target)

        return False, f"Action '{action}' requires dispatcher callback."

    @staticmethod
    def _open_uri(uri: str) -> Tuple[bool, str]:
        if sys.platform == "win32":
            os.startfile(uri)  # noqa: S606 - allowlisted ms-settings/app URIs only
            return True, f"Launched {uri}"
        return False, f"URI launch '{uri}' only supported on Windows."


class GestureWheelController:
    """Headless state machine for the futuristic radial Gesture Wheel."""

    def __init__(
        self,
        dispatcher: GestureOSDispatcher,
        mode_manager: InteractionModeManager,
        config: Optional[GestureWheelConfig] = None,
        config_path: Optional[Path] = None,
        action_executor: Optional[Callable[[str], Tuple[bool, str]]] = None,
    ) -> None:
        self._dispatcher = dispatcher
        self._mode_manager = mode_manager
        self._config_path = config_path
        self.config = config or (
            load_wheel_config(config_path) if config_path else GestureWheelConfig.default()
        )
        validate_wheel_config(self.config)
        self._executor = action_executor or WindowsWheelActionExecutor().execute

        self.is_open: bool = False
        self._open_hold_start: Optional[float] = None
        self._anchor_xy: Optional[Tuple[float, float]] = None
        self._smoothed_dx: float = 0.0
        self._smoothed_dy: float = 0.0
        self._last_activity_ts: float = 0.0
        self._pinch_active: bool = False

        self.highlighted_item_id: Optional[str] = None
        self.highlighted_ring: Optional[str] = None
        self.pending_confirmation_item: Optional[WheelSectorItem] = None
        self.pending_confirmation_ts: float = 0.0
        self.last_selected_item_id: Optional[str] = None
        self.last_action_message: str = ""
        self.orb_offset_xy: Tuple[float, float] = (0.0, 0.0)

        self._mode_manager.register_cancel_hook(
            InteractionMode.GESTURE_WHEEL, self._on_mode_cancelled
        )

    def _on_mode_cancelled(self, reason: str) -> None:
        self.is_open = False
        self._open_hold_start = None
        self._anchor_xy = None
        self._smoothed_dx = 0.0
        self._smoothed_dy = 0.0
        self.orb_offset_xy = (0.0, 0.0)
        self.highlighted_item_id = None
        self.highlighted_ring = None
        self.pending_confirmation_item = None
        self._pinch_active = False

    def close(self, reason: str = "closed") -> None:
        if not self.is_open:
            self._open_hold_start = None
            return
        self._on_mode_cancelled(reason)
        if self._mode_manager.active_mode == InteractionMode.GESTURE_WHEEL:
            self._mode_manager.restore_default(reason=reason)

    def confirm_pending_action(self) -> Tuple[bool, str]:
        """Explicitly confirm a pending restricted wheel action (e.g. Lock)."""
        item = self.pending_confirmation_item
        if item is None:
            return False, "No pending action awaiting confirmation."
        self.pending_confirmation_item = None
        ok, msg = self._executor(item.action)
        self.last_action_message = msg
        self.last_selected_item_id = item.id
        self.close("action_confirmed")
        return ok, msg

    def cancel_pending_action(self) -> None:
        self.pending_confirmation_item = None

    def process_frame(
        self,
        stabilized: StabilizedGestureOutput,
        tracked_frame: TrackedHandsFrame,
    ) -> Dict[str, Any]:
        """Update wheel state from one stabilized tracking frame."""
        ts = stabilized.raw.timestamp
        if self._dispatcher.state != OSExecutionState.ACTIVE:
            if self.is_open:
                self.close(f"os_{self._dispatcher.state.value}")
            self._open_hold_start = None
            return self.get_state()

        hand_name = self.config.controlling_hand
        hand = next((h for h in tracked_frame.hands if h.handedness == hand_name), None)
        gesture = (
            stabilized.right_gesture if hand_name == "Right" else stabilized.left_gesture
        ) or "none"

        # Expire pending lock confirmation
        if (
            self.pending_confirmation_item is not None
            and (ts - self.pending_confirmation_ts) > self.config.lock_confirmation_timeout_sec
        ):
            self.pending_confirmation_item = None

        if hand is None:
            self._open_hold_start = None
            if self.is_open:
                self.close("hand_lost")
            return self.get_state()

        # Wrist or middle MCP center in normalized [0, 1] coordinates
        cx, cy = hand.landmarks[9].x, hand.landmarks[9].y

        if not self.is_open:
            if gesture == self.config.open_gesture:
                if self._open_hold_start is None:
                    self._open_hold_start = ts
                elif (ts - self._open_hold_start) >= self.config.open_hold_sec:
                    self._open_wheel(cx, cy, ts)
            else:
                self._open_hold_start = None
            return self.get_state()

        # Wheel is open: check close conditions
        if gesture == self.config.close_gesture:
            self.close("fist_detected")
            return self.get_state()

        if (ts - self._last_activity_ts) >= self.config.idle_timeout_sec:
            self.close("idle_timeout")
            return self.get_state()

        # Update smoothed hand direction relative to anchor
        assert self._anchor_xy is not None
        raw_dx = (cx - self._anchor_xy[0]) * self.config.sensitivity * 4.0
        raw_dy = (cy - self._anchor_xy[1]) * self.config.sensitivity * 4.0
        alpha = self.config.smoothing_alpha
        self._smoothed_dx = alpha * raw_dx + (1.0 - alpha) * self._smoothed_dx
        self._smoothed_dy = alpha * raw_dy + (1.0 - alpha) * self._smoothed_dy

        mag = math.hypot(self._smoothed_dx, self._smoothed_dy)
        self.orb_offset_xy = (
            max(-1.0, min(1.0, self._smoothed_dx)),
            max(-1.0, min(1.0, self._smoothed_dy)),
        )

        if mag > self.config.dead_zone:
            self._last_activity_ts = ts
            angle = math.degrees(math.atan2(self._smoothed_dy, self._smoothed_dx))
            if angle < 0:
                angle += 360.0
            if mag >= 0.72 and self.config.outer_ring:
                ring_items = [i for i in self.config.outer_ring if i.enabled]
                ring_name = "outer"
            else:
                ring_items = [i for i in self.config.main_ring if i.enabled]
                ring_name = "main"
            if ring_items:
                idx = int((angle / 360.0) * len(ring_items)) % len(ring_items)
                self.highlighted_item_id = ring_items[idx].id
                self.highlighted_ring = ring_name
        else:
            self.highlighted_item_id = None
            self.highlighted_ring = None

        # Pinch detection using thumb tip (4) and index tip (8) normalized by palm size (0-9)
        thumb = hand.landmarks[4]
        index = hand.landmarks[8]
        palm = math.hypot(
            hand.landmarks[9].x - hand.landmarks[0].x,
            hand.landmarks[9].y - hand.landmarks[0].y,
        ) or 1e-6
        pinch_ratio = math.hypot(thumb.x - index.x, thumb.y - index.y) / palm
        is_pinch = gesture == self.config.select_gesture or pinch_ratio <= self.config.pinch_threshold

        if is_pinch and not self._pinch_active:
            self._pinch_active = True
            self._last_activity_ts = ts
            self._handle_selection(ts)
        elif not is_pinch:
            self._pinch_active = False

        return self.get_state()

    def _open_wheel(self, cx: float, cy: float, ts: float) -> None:
        self._mode_manager.switch_mode(InteractionMode.GESTURE_WHEEL, reason="open_palm_hold")
        self.is_open = True
        self._anchor_xy = (cx, cy)
        self._smoothed_dx = 0.0
        self._smoothed_dy = 0.0
        self._last_activity_ts = ts
        self._open_hold_start = None
        self.last_action_message = ""

    def _handle_selection(self, ts: float) -> None:
        if not self.highlighted_item_id:
            return
        all_items = [*self.config.main_ring, *self.config.outer_ring]
        item = next((i for i in all_items if i.id == self.highlighted_item_id), None)
        if item is None:
            return

        if item.requires_confirmation or item.action == "lock_workstation":
            if (
                self.pending_confirmation_item is not None
                and self.pending_confirmation_item.id == item.id
            ):
                self.confirm_pending_action()
                return
            self.pending_confirmation_item = item
            self.pending_confirmation_ts = ts
            self.last_action_message = f"Confirm '{item.label}' (pinch again or click Confirm)."
            return

        ok, msg = self._executor(item.action)
        self.last_selected_item_id = item.id
        self.last_action_message = msg
        if ok:
            self.close("item_selected")

    def get_state(self) -> Dict[str, Any]:
        return {
            "is_open": self.is_open,
            "highlighted_item_id": self.highlighted_item_id,
            "highlighted_ring": self.highlighted_ring,
            "orb_offset_xy": list(self.orb_offset_xy),
            "pending_confirmation": (
                asdict(self.pending_confirmation_item)
                if self.pending_confirmation_item is not None
                else None
            ),
            "last_selected_item_id": self.last_selected_item_id,
            "last_action_message": self.last_action_message,
            "config": asdict(self.config),
        }
