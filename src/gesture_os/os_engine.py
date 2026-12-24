"""Unified Gesture OS Engine integrating all Phase 4 controllers and safety."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

from config.settings import GestureOSConfig
from src.gesture_os.air_dial import AirDialController
from src.gesture_os.air_drawing import AirDrawingController
from src.gesture_os.app_context import PerAppContextController
from src.gesture_os.brightness_controller import BrightnessController
from src.gesture_os.calibration import CalibrationManager, UserProfile
from src.gesture_os.click_controller import ClickController
from src.gesture_os.drag_controller import DragController
from src.gesture_os.gesture_wheel import GestureWheelController, WindowsWheelActionExecutor
from src.gesture_os.media_controller import MediaController
from src.gesture_os.mode_manager import InteractionMode, InteractionModeManager
from src.gesture_os.os_core import (
    GestureOSDispatcher,
    OSActionResult,
    OSExecutionState,
)
from src.gesture_os.presentation_mode import PresentationModeController
from src.gesture_os.quick_pause import QuickPauseController
from src.gesture_os.safety import PermissionTier, SafetyGuard
from src.gesture_os.scroll_controller import ScrollController
from src.gesture_os.two_hand_shortcuts import TwoHandShortcutManager
from src.gesture_os.two_hand_zoom import TwoHandZoomController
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
        self.mode_manager = InteractionModeManager(self.dispatcher)
        self.quick_pause = QuickPauseController(self.dispatcher)
        self.app_context = PerAppContextController()
        self._wheel_executor = WindowsWheelActionExecutor()
        self.wheel = GestureWheelController(
            self.dispatcher,
            self.mode_manager,
            action_executor=self._execute_wheel_action,
        )
        self.air_dial = AirDialController(
            self.dispatcher, self.mode_manager, self.volume, self.brightness
        )
        self.air_drawing = AirDrawingController(self.dispatcher, self.mode_manager)
        self.presentation = PresentationModeController(
            self.dispatcher, self.mode_manager, self.mouse
        )
        self.two_hand_zoom = TwoHandZoomController(
            self.dispatcher, self.mode_manager, self.scroll
        )

        self.cursor_control_enabled: bool = True
        self._register_all_actions()
        self.register_default_mappings()

    def _execute_wheel_action(self, action: str) -> Tuple[bool, str]:
        if action.startswith("browser_"):
            return self.app_context.execute_browser_action(action)
        if action == "media_play_pause":
            self.media.backend.play_pause()
            return True, "Media play/pause toggled."
        if action == "media_next":
            self.media.backend.next_track()
            return True, "Skipped to next track."
        if action == "media_previous":
            self.media.backend.previous_track()
            return True, "Returned to previous track."
        if action == "volume_mute":
            self.volume.backend.toggle_mute()
            return True, "Volume mute toggled."
        if action == "switch_mode_air_drawing":
            self.mode_manager.switch_mode(InteractionMode.AIR_DRAWING, "wheel")
            return True, "Switched to Air Drawing mode."
        if action == "switch_mode_presentation":
            self.mode_manager.switch_mode(InteractionMode.PRESENTATION, "wheel")
            return True, "Switched to Presentation mode."
        if action == "switch_mode_air_dial":
            self.mode_manager.switch_mode(InteractionMode.AIR_DIAL, "wheel")
            return True, "Switched to Air Dial mode."
        if action == "switch_mode_two_hand_zoom":
            self.mode_manager.switch_mode(InteractionMode.TWO_HAND_ZOOM, "wheel")
            return True, "Switched to Two-Hand Zoom mode."
        return self._wheel_executor.execute(action)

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
        self.quick_pause.process_frame(stabilized)

        if self.dispatcher.state != OSExecutionState.ACTIVE:
            if self.wheel.is_open:
                self.wheel.close(f"os_{self.dispatcher.state.value}")
            return GestureOSFrameReport(
                state=self.dispatcher.state,
                cursor_pos=None,
                drag_state=self.drag.state.value,
                actions_executed=(),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 4),
            )

        ts = stabilized.raw.timestamp
        mode = self.mode_manager.active_mode
        if mode in (InteractionMode.VIRTUAL_MOUSE, InteractionMode.GESTURE_WHEEL):
            self.wheel.process_frame(stabilized, tracked_frame)
            mode = self.mode_manager.active_mode

        cursor_pos: Optional[Tuple[int, int]] = None
        all_results: List[OSActionResult] = []

        if mode == InteractionMode.AIR_DRAWING:
            self.air_drawing.process_frame(stabilized, tracked_frame)
        elif mode == InteractionMode.PRESENTATION:
            self.presentation.process_frame(stabilized, tracked_frame)
        elif mode == InteractionMode.AIR_DIAL:
            self.air_dial.process_frame(stabilized, tracked_frame)
        elif mode == InteractionMode.TWO_HAND_ZOOM:
            self.two_hand_zoom.process_frame(stabilized, tracked_frame)
        elif mode == InteractionMode.VIRTUAL_MOUSE:
            if self.cursor_control_enabled and not self.mode_manager.is_cursor_suspended:
                drag_state = self.drag.process_frame(tracked_frame, ts)
                if drag_state.value != "dragging":
                    cursor_pos = self.mouse.update_from_frame(tracked_frame)
                    self.click.process_frame(tracked_frame, ts)
            shortcut_results = self.shortcuts.process(stabilized, tracked_frame)
            dispatch_results = self.dispatcher.process(stabilized, tracked_frame)
            all_results = shortcut_results + dispatch_results

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 4)
        return GestureOSFrameReport(
            state=self.dispatcher.state,
            cursor_pos=cursor_pos,
            drag_state=self.drag.state.value,
            actions_executed=tuple(all_results),
            latency_ms=elapsed_ms,
        )
