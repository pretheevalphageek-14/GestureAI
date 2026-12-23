"""Unified Gesture OS Engine integrating all Phase 4 controllers and safety."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

from config.settings import GestureOSConfig
from src.gesture_os.brightness_controller import BrightnessController
from src.gesture_os.calibration import CalibrationManager, UserProfile
from src.gesture_os.click_controller import ClickController
from src.gesture_os.drag_controller import DragController
from src.gesture_os.media_controller import MediaController
from src.gesture_os.os_core import (
    GestureOSDispatcher,
    OSActionResult,
    OSExecutionState,
)
from src.gesture_os.safety import PermissionTier, SafetyGuard
from src.gesture_os.scroll_controller import ScrollController
from src.gesture_os.two_hand_shortcuts import TwoHandShortcutManager
from src.gesture_os.virtual_keyboard import VirtualKeyboard
from src.gesture_os.virtual_mouse import VirtualMouse
from src.gesture_os.volume_controller import VolumeController
from src.gesture_os.window_controller import WindowController
from src.recognition.prediction_smoother import StabilizedGestureOutput
from src.tracking.landmark_tracker import TrackedHandsFrame


@dataclass(frozen=True)
class GestureOSFrameReport:
    """Per-frame execution summary and measured latency for Gesture OS."""

    state: OSExecutionState
    cursor_pos: Optional[Tuple[int, int]]
    drag_state: str
    actions_executed: Tuple[OSActionResult, ...]
    latency_ms: float


class GestureOSEngine:
    """Top-level orchestrator for all Phase 4 Gesture OS controllers."""

    def __init__(
        self,
        config: Optional[GestureOSConfig] = None,
        virtual_mouse: Optional[VirtualMouse] = None,
        click_controller: Optional[ClickController] = None,
        drag_controller: Optional[DragController] = None,
        scroll_controller: Optional[ScrollController] = None,
        volume_controller: Optional[VolumeController] = None,
        brightness_controller: Optional[BrightnessController] = None,
        media_controller: Optional[MediaController] = None,
        virtual_keyboard: Optional[VirtualKeyboard] = None,
        window_controller: Optional[WindowController] = None,
    ) -> None:
        self.dispatcher = GestureOSDispatcher(config=config)
        self.mouse = virtual_mouse or VirtualMouse()
        self.click = click_controller or ClickController()
        self.drag = drag_controller or DragController(virtual_mouse=self.mouse)
        self.scroll = scroll_controller or ScrollController()
        self.volume = volume_controller or VolumeController()
        self.brightness = brightness_controller or BrightnessController()
        self.media = media_controller or MediaController()
        self.keyboard = virtual_keyboard or VirtualKeyboard()
        self.window = window_controller or WindowController()
        self.shortcuts = TwoHandShortcutManager(self.dispatcher)
        self.calibration = CalibrationManager()
        self.safety = SafetyGuard(self.dispatcher, drag_controller=self.drag)

        self.cursor_control_enabled: bool = True
        self._register_all_actions()
        self.register_default_mappings()

    def register_default_mappings(self) -> None:
        """Register safe, non-destructive default gesture-to-OS mappings."""
        if self.dispatcher.list_mappings():
            return
        self.dispatcher.add_mapping(
            "peace_sign", "scroll", target="Right", trigger_on="held", cooldown_sec=0.03
        )
        self.dispatcher.add_mapping(
            "thumbs_up", "volume_up", target="Right", trigger_on="started", cooldown_sec=0.45
        )
        self.dispatcher.add_mapping(
            "thumbs_down", "volume_down", target="Right", trigger_on="started", cooldown_sec=0.45
        )
        self.dispatcher.add_mapping(
            "rock_sign", "media_play_pause", target="Right", trigger_on="started", cooldown_sec=0.80
        )
        self.dispatcher.add_mapping(
            "call_me", "media_next", target="Right", trigger_on="started", cooldown_sec=0.80
        )

    def _register_all_actions(self) -> None:
        reg = self.dispatcher.registry
        reg.register("cursor_move", self.mouse.handle_action)
        reg.register("left_click", self.click.handle_left_click)
        reg.register("double_click", self.click.handle_double_click)
        reg.register("right_click", self.click.handle_right_click)
        reg.register("scroll", self.scroll.handle_action)
        reg.register("volume_up", self.volume.handle_volume_up)
        reg.register("volume_down", self.volume.handle_volume_down)
        reg.register("volume_mute", self.volume.handle_mute)
        reg.register("volume_continuous", self.volume.handle_continuous)
        reg.register("brightness_up", self.brightness.handle_brightness_up)
        reg.register("brightness_down", self.brightness.handle_brightness_down)
        reg.register("brightness_continuous", self.brightness.handle_continuous)
        reg.register("media_play_pause", self.media.handle_play_pause)
        reg.register("media_next", self.media.handle_next_track)
        reg.register("media_previous", self.media.handle_previous_track)
        reg.register("media_mute", self.media.handle_mute)
        reg.register("key_special", self.keyboard.handle_special_key)
        reg.register("window_minimize", self.window.handle_minimize)
        reg.register("window_maximize", self.window.handle_maximize)
        reg.register("window_restore", self.window.handle_restore)
        reg.register("window_switch_app", self.window.handle_switch_app)
        reg.register("window_switch", self.window.handle_switch_window)
        reg.register("window_snap_left", self.window.handle_snap_left)
        reg.register("window_snap_right", self.window.handle_snap_right)
        reg.register("launch_app", self.window.handle_launch_app)

        self.safety.set_action_tier("launch_app", PermissionTier.RESTRICTED)
        self.safety.set_action_tier("window_switch_app", PermissionTier.ELEVATED)

    def apply_profile(self, profile: UserProfile) -> None:
        """Apply a personalized UserProfile across mouse, click, and scroll."""
        self.calibration.apply_profile(profile, self.mouse, self.click, self.scroll)

    def process_frame(
        self,
        stabilized: StabilizedGestureOutput,
        tracked_frame: TrackedHandsFrame,
    ) -> GestureOSFrameReport:
        """Execute Gesture OS controllers for one stabilized dual-hand frame."""
        start = time.perf_counter()
        if self.dispatcher.state != OSExecutionState.ACTIVE:
            return GestureOSFrameReport(
                state=self.dispatcher.state,
                cursor_pos=None,
                drag_state=self.drag.state.value,
                actions_executed=(),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 4),
            )

        ts = stabilized.raw.timestamp
        cursor_pos: Optional[Tuple[int, int]] = None
        if self.cursor_control_enabled:
            drag_state = self.drag.process_frame(tracked_frame, ts)
            if drag_state.value != "dragging":
                cursor_pos = self.mouse.update_from_frame(tracked_frame)
                self.click.process_frame(tracked_frame, ts)

        shortcut_results = self.shortcuts.process(stabilized, tracked_frame)
        dispatch_results = self.dispatcher.process(stabilized, tracked_frame)
        all_results: List[OSActionResult] = shortcut_results + dispatch_results

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 4)
        return GestureOSFrameReport(
            state=self.dispatcher.state,
            cursor_pos=cursor_pos,
            drag_state=self.drag.state.value,
            actions_executed=tuple(all_results),
            latency_ms=elapsed_ms,
        )
