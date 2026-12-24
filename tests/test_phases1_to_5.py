"""Comprehensive unit and integration tests for Phases 1 to 5."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from fastapi.testclient import TestClient

from src.api.server import create_app
from src.dashboard.app_state import CommandCenterService
from src.gesture_os.air_dial import AirDialController
from src.gesture_os.air_drawing import AirDrawingController
from src.gesture_os.app_context import ForegroundAppInfo, PerAppContextController
from src.gesture_os.brightness_controller import BrightnessController, NullBrightnessBackend
from src.gesture_os.gesture_wheel import (
    GestureWheelConfig,
    GestureWheelController,
    WheelSectorItem,
    validate_wheel_config,
)
from src.gesture_os.mode_manager import InteractionMode, InteractionModeManager
from src.gesture_os.os_core import GestureOSDispatcher, OSExecutionState
from src.gesture_os.presentation_mode import PresentationModeController
from src.gesture_os.quick_pause import QuickPauseController
from src.gesture_os.scroll_controller import NullScrollBackend, ScrollController
from src.gesture_os.two_hand_zoom import TwoHandZoomController
from src.gesture_os.virtual_mouse import NullMouseBackend, VirtualMouse
from src.gesture_os.volume_controller import NullVolumeBackend, VolumeController
from src.isl.isl_vision_model import ISLVisionModel, ISLVisionPrediction
from src.isl.live_captions import LiveCaptionsController
from src.isl.practice_mode import ISLPracticeController
from src.isl.tts_engine import ISLTTSController, NullTTSBackend
from src.platform.auto_lock import AutoLockConfig, AutoLockController
from src.recognition.gesture_classifier import (
    CombinedGestureResult,
    HandGestureSummary,
    UnifiedGestureOutput,
)
from src.recognition.prediction_smoother import StabilizedGestureOutput
from src.tracking.landmark_tracker import HandLandmarks, LandmarkPoint, TrackedHandsFrame


def _make_landmarks(
    wrist=(0.5, 0.5),
    mcp=(0.5, 0.4),
    thumb=(0.45, 0.35),
    index=(0.55, 0.35),
):
    pts = [
        LandmarkPoint(landmark_id=i, x=0.5, y=0.5, z=0.0, pixel_x=640, pixel_y=360)
        for i in range(21)
    ]
    pts[0] = LandmarkPoint(0, wrist[0], wrist[1], 0.0, int(wrist[0] * 1280), int(wrist[1] * 720))
    pts[4] = LandmarkPoint(4, thumb[0], thumb[1], 0.0, int(thumb[0] * 1280), int(thumb[1] * 720))
    pts[8] = LandmarkPoint(8, index[0], index[1], 0.0, int(index[0] * 1280), int(index[1] * 720))
    pts[9] = LandmarkPoint(9, mcp[0], mcp[1], 0.0, int(mcp[0] * 1280), int(mcp[1] * 720))
    return tuple(pts)


def _make_frame(
    ts: float,
    right_gesture: str = "none",
    left_gesture: str = "none",
    right_dynamic: str = "none",
    right_lms=None,
    left_lms=None,
    combined: str = "none",
):
    hands = []
    right_summary = None
    left_summary = None
    if right_lms is not None:
        hands.append(HandLandmarks(0, "Right", 0.95, right_lms))
        right_summary = HandGestureSummary(
            hand="Right",
            finger_count=5,
            gesture=right_gesture,
            gesture_type="static",
            confidence=0.92,
            finger_states={},
            palm_facing="front",
            static_gesture=right_gesture,
            dynamic_gesture=right_dynamic,
        )
    if left_lms is not None:
        hands.append(HandLandmarks(1, "Left", 0.95, left_lms))
        left_summary = HandGestureSummary(
            hand="Left",
            finger_count=5,
            gesture=left_gesture,
            gesture_type="static",
            confidence=0.92,
            finger_states={},
            palm_facing="front",
            static_gesture=left_gesture,
            dynamic_gesture="none",
        )

    raw = UnifiedGestureOutput(
        timestamp=ts,
        hands_detected=len(hands),
        combined_finger_count=5 * len(hands),
        left_hand=left_summary,
        right_hand=right_summary,
        combined_gesture=CombinedGestureResult(
            left_gesture=left_gesture if left_lms is not None else None,
            right_gesture=right_gesture if right_lms is not None else None,
            name=combined,
            active_relations=(),
            relative_position=None,
            inter_hand_distance=None,
            detected=combined != "none",
            confidence=0.9 if combined != "none" else 0.0,
        ),
        processing_time_ms=1.0,
    )
    stabilized = StabilizedGestureOutput(
        raw=raw,
        left_gesture=left_gesture if left_lms is not None else "none",
        left_confidence=0.92 if left_lms is not None else 0.0,
        right_gesture=right_gesture if right_lms is not None else "none",
        right_confidence=0.92 if right_lms is not None else 0.0,
        combined_gesture=combined,
        combined_confidence=0.9 if combined != "none" else 0.0,
        events=(),
    )
    tracked = TrackedHandsFrame(hands=tuple(hands))
    return stabilized, tracked


class TestPhase1GestureWheel(unittest.TestCase):
    def setUp(self):
        self.dispatcher = GestureOSDispatcher()
        self.dispatcher.enable()
        self.mode_mgr = InteractionModeManager(self.dispatcher)
        self.executed = []
        self.wheel = GestureWheelController(
            self.dispatcher,
            self.mode_mgr,
            action_executor=lambda a: (self.executed.append(a) or (True, f"ok:{a}")),
        )

    def test_open_hold_0_8s_and_cursor_suspension(self):
        lms = _make_landmarks()
        s1, t1 = _make_frame(1.0, right_gesture="open_palm", right_lms=lms)
        self.wheel.process_frame(s1, t1)
        self.assertFalse(self.wheel.is_open)
        self.assertFalse(self.mode_mgr.is_cursor_suspended)

        s2, t2 = _make_frame(1.85, right_gesture="open_palm", right_lms=lms)
        self.wheel.process_frame(s2, t2)
        self.assertTrue(self.wheel.is_open)
        self.assertEqual(self.mode_mgr.active_mode, InteractionMode.GESTURE_WHEEL)
        self.assertTrue(self.mode_mgr.is_cursor_suspended)

    def test_dead_zone_sector_selection_and_pinch(self):
        lms = _make_landmarks(mcp=(0.5, 0.5))
        self.wheel.process_frame(*_make_frame(1.0, "open_palm", right_lms=lms))
        self.wheel.process_frame(*_make_frame(1.9, "open_palm", right_lms=lms))
        self.assertTrue(self.wheel.is_open)

        # Within center dead zone
        self.wheel.process_frame(*_make_frame(2.0, "open_palm", right_lms=_make_landmarks(mcp=(0.51, 0.5))))
        self.assertIsNone(self.wheel.highlighted_item_id)

        # Move right -> highlight main sector, then pinch to select
        moved = _make_landmarks(mcp=(0.65, 0.5), thumb=(0.65, 0.5), index=(0.651, 0.5))
        self.wheel.process_frame(*_make_frame(2.1, "pinch", right_lms=moved))
        self.assertEqual(len(self.executed), 1)
        self.assertFalse(self.wheel.is_open)
        self.assertEqual(self.mode_mgr.active_mode, InteractionMode.VIRTUAL_MOUSE)

    def test_fist_hand_loss_idle_and_estop_close(self):
        lms = _make_landmarks(mcp=(0.5, 0.5))
        # Fist close
        self.wheel.process_frame(*_make_frame(1.0, "open_palm", right_lms=lms))
        self.wheel.process_frame(*_make_frame(1.9, "open_palm", right_lms=lms))
        self.wheel.process_frame(*_make_frame(2.0, "closed_fist", right_lms=lms))
        self.assertFalse(self.wheel.is_open)

        # Hand loss close
        self.wheel.process_frame(*_make_frame(3.0, "open_palm", right_lms=lms))
        self.wheel.process_frame(*_make_frame(3.9, "open_palm", right_lms=lms))
        self.assertTrue(self.wheel.is_open)
        self.wheel.process_frame(*_make_frame(4.0, "none", right_lms=None))
        self.assertFalse(self.wheel.is_open)

        # Idle 5s close
        self.wheel.process_frame(*_make_frame(5.0, "open_palm", right_lms=lms))
        self.wheel.process_frame(*_make_frame(5.9, "open_palm", right_lms=lms))
        self.wheel.process_frame(*_make_frame(11.0, "open_palm", right_lms=lms))
        self.assertFalse(self.wheel.is_open)

        # Emergency Stop close
        self.wheel.process_frame(*_make_frame(12.0, "open_palm", right_lms=lms))
        self.wheel.process_frame(*_make_frame(12.9, "open_palm", right_lms=lms))
        self.dispatcher.emergency_stop("test")
        self.wheel.process_frame(*_make_frame(13.0, "open_palm", right_lms=lms))
        self.assertFalse(self.wheel.is_open)

    def test_lock_requires_explicit_confirmation(self):
        cfg = GestureWheelConfig(
            main_ring=[
                WheelSectorItem("lock_sec", "Lock", "lock", "lock_workstation", "main", 0, requires_confirmation=True)
            ]
        )
        wheel = GestureWheelController(
            self.dispatcher,
            self.mode_mgr,
            config=cfg,
            action_executor=lambda a: (self.executed.append(a) or (True, "locked")),
        )
        wheel.process_frame(*_make_frame(1.0, "open_palm", right_lms=_make_landmarks(mcp=(0.5, 0.5))))
        wheel.process_frame(*_make_frame(1.9, "open_palm", right_lms=_make_landmarks(mcp=(0.5, 0.5))))
        moved = _make_landmarks(mcp=(0.65, 0.5), thumb=(0.65, 0.5), index=(0.651, 0.5))
        wheel.process_frame(*_make_frame(2.0, "pinch", right_lms=moved))
        # First pinch sets pending confirmation, does NOT lock immediately
        self.assertEqual(self.executed, [])
        self.assertIsNotNone(wheel.pending_confirmation_item)
        ok, _ = wheel.confirm_pending_action()
        self.assertTrue(ok)
        self.assertEqual(self.executed, ["lock_workstation"])

    def test_invalid_wheel_config_rejected(self):
        bad = GestureWheelConfig(
            main_ring=[WheelSectorItem("x", "Bad", "x", "rm -rf /", "main", 0)]
        )
        with self.assertRaises(ValueError):
            validate_wheel_config(bad)

    def test_pyside6_wheel_overlay_offscreen(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from src.ui.gesture_wheel_window import GestureWheelWindow

        app = QApplication.instance() or QApplication([])
        win = GestureWheelWindow(self.wheel.get_state)
        win.sync_from_backend()
        win.stop_polling()
        self.assertIsNotNone(app)


class TestPhase2And3Controls(unittest.TestCase):
    def setUp(self):
        self.dispatcher = GestureOSDispatcher()
        self.dispatcher.enable()
        self.mode_mgr = InteractionModeManager(self.dispatcher)

    def test_quick_pause_separate_from_estop(self):
        qp = QuickPauseController(self.dispatcher)
        s1, _ = _make_frame(1.0, right_lms=_make_landmarks(), left_lms=_make_landmarks(), combined="two_hand_os_pause")
        s2, _ = _make_frame(1.7, right_lms=_make_landmarks(), left_lms=_make_landmarks(), combined="two_hand_os_pause")
        qp.process_frame(s1)
        self.assertTrue(qp.process_frame(s2))
        self.assertEqual(self.dispatcher.state, OSExecutionState.PAUSED)

        # Resume intentionally
        s3, _ = _make_frame(3.0, right_lms=_make_landmarks(), left_lms=_make_landmarks(), combined="two_hand_os_pause")
        s4, _ = _make_frame(3.7, right_lms=_make_landmarks(), left_lms=_make_landmarks(), combined="two_hand_os_pause")
        qp.process_frame(s3)
        self.assertTrue(qp.process_frame(s4))
        self.assertEqual(self.dispatcher.state, OSExecutionState.ACTIVE)

        # Emergency stop cannot be overridden by quick pause resume
        self.dispatcher.emergency_stop("safety")
        self.assertFalse(qp.resume("attempt"))
        self.assertEqual(self.dispatcher.state, OSExecutionState.EMERGENCY_STOPPED)

    def test_per_app_context_blocks_browser_actions_on_non_browser(self):
        kb = MagicMock()
        ctx = PerAppContextController(
            detector=lambda: ForegroundAppInfo("notepad.exe", "Untitled", "general"),
            keyboard_backend=kb,
        )
        ok, _ = ctx.execute_browser_action("browser_new_tab")
        self.assertFalse(ok)
        kb.press_combo.assert_not_called()

        ctx2 = PerAppContextController(
            detector=lambda: ForegroundAppInfo("chrome.exe", "GitHub", "browser"),
            keyboard_backend=kb,
        )
        ok2, _ = ctx2.execute_browser_action("browser_new_tab")
        self.assertTrue(ok2)
        kb.press_combo.assert_called_once_with(("CTRL", "T"))

    def test_air_dial_pinch_rotate_and_hand_loss(self):
        vol_backend = NullVolumeBackend()
        vol = VolumeController(backend=vol_backend)
        bri = BrightnessController(backend=NullBrightnessBackend())
        dial = AirDialController(self.dispatcher, self.mode_mgr, vol, bri)
        self.mode_mgr.switch_mode(InteractionMode.AIR_DIAL, "test")

        # Hand rotated from 0 deg to +30 deg while pinching
        l1 = _make_landmarks(wrist=(0.5, 0.5), mcp=(0.6, 0.5), thumb=(0.5, 0.5), index=(0.501, 0.5))
        l2 = _make_landmarks(wrist=(0.5, 0.5), mcp=(0.586, 0.55), thumb=(0.5, 0.5), index=(0.501, 0.5))
        dial.process_frame(*_make_frame(1.0, "pinch", right_lms=l1))
        st = dial.process_frame(*_make_frame(1.1, "pinch", right_lms=l2))
        self.assertGreater(st["value"], 0.5)

        st_lost = dial.process_frame(*_make_frame(1.2, "none", right_lms=None))
        self.assertTrue(st_lost["paused_on_hand_loss"])

    def test_air_drawing_presentation_zoom_and_mode_cancel(self):
        draw = AirDrawingController(self.dispatcher, self.mode_mgr)
        self.mode_mgr.switch_mode(InteractionMode.AIR_DRAWING, "test")
        draw.process_frame(*_make_frame(1.0, "pointing", right_lms=_make_landmarks(index=(0.2, 0.2))))
        draw.process_frame(*_make_frame(1.1, "pointing", right_lms=_make_landmarks(index=(0.4, 0.4))))
        self.assertEqual(draw.get_state()["stroke_count"], 1)

        with tempfile.TemporaryDirectory() as td:
            out = draw.save_png(Path(td) / "test_draw.png")
            self.assertTrue(out.exists())

        # Switching to Presentation mode cancels Air Drawing cleanly
        kb = MagicMock()
        pres = PresentationModeController(
            self.dispatcher, self.mode_mgr, VirtualMouse(backend=NullMouseBackend()), keyboard_backend=kb
        )
        self.mode_mgr.switch_mode(InteractionMode.PRESENTATION, "test")
        pres.process_frame(*_make_frame(2.0, "none", right_dynamic="swipe_right", right_lms=_make_landmarks()))
        pres.process_frame(*_make_frame(2.2, "none", right_dynamic="swipe_right", right_lms=_make_landmarks()))
        # Debounce prevents repeated slide change within 0.9s
        kb.press_key.assert_called_once_with("RIGHT")

        # Two-Hand Zoom
        zoomed = []
        zoom = TwoHandZoomController(
            self.dispatcher,
            self.mode_mgr,
            ScrollController(backend=NullScrollBackend()),
            zoom_callback=lambda d: zoomed.append(d),
        )
        self.mode_mgr.switch_mode(InteractionMode.TWO_HAND_ZOOM, "test")
        zoom.process_frame(
            *_make_frame(3.0, right_lms=_make_landmarks(mcp=(0.6, 0.5)), left_lms=_make_landmarks(mcp=(0.4, 0.5)))
        )
        zoom.process_frame(
            *_make_frame(3.3, right_lms=_make_landmarks(mcp=(0.75, 0.5)), left_lms=_make_landmarks(mcp=(0.25, 0.5)))
        )
        self.assertTrue(any(z > 0 for z in zoomed))
        # One-hand loss resets safely
        st_loss = zoom.process_frame(*_make_frame(3.5, right_lms=_make_landmarks(), left_lms=None))
        self.assertEqual(st_loss["last_direction"], "paused_hand_loss")


class TestPhase4And5(unittest.TestCase):
    def test_isl_practice_requires_loaded_model_and_evaluates(self):
        model = ISLVisionModel(model_dir=Path("models/pretrained/isl"))
        practice = ISLPracticeController(model, prep_duration_sec=0.5)
        if not model.is_loaded:
            with self.assertRaises(RuntimeError):
                practice.start_session("A", now=1.0)
            # Simulate loaded model for evaluation flow test
            model.model = object()
            model.scaler = object()
        practice.start_session("A", now=1.0)
        practice.evaluate_prediction(
            ISLVisionPrediction(
                letter="A",
                confidence=0.91,
                inference_latency_ms=5.0,
                status="PREDICTED",
                hand_count=1,
            ),
            now=1.6,
        )
        st = practice.get_state(now=1.7)
        self.assertEqual(st["phase"], "result")
        self.assertTrue(st["last_attempt"]["matched"])

    def test_live_captions_duplicate_suppression_suggestions_and_tts(self):
        cap = LiveCaptionsController(tts=ISLTTSController(backend=NullTTSBackend()))
        cap.ingest_prediction("H", 0.9, 1.0)
        cap.ingest_prediction("H", 0.9, 1.2)  # duplicate suppressed
        cap.ingest_prediction("E", 0.9, 1.5)
        cap.ingest_prediction("UNKNOWN", 0.2, 1.7)
        self.assertEqual(cap.text_buffer, "HE")
        self.assertIn("HELLO", cap.get_suggestions())
        cap.apply_suggestion("HELLO")
        self.assertEqual(cap.text_buffer, "HELLO ")

    def test_auto_lock_default_off_opt_in_countdown_and_cancel(self):
        dispatcher = GestureOSDispatcher()
        locked = []
        present_flag = [True]
        lock = AutoLockController(
            dispatcher,
            presence_detector=lambda _f: present_flag[0],
            lock_fn=lambda: locked.append(True) or True,
            config=AutoLockConfig(enabled=False, absence_grace_sec=1.0, inactivity_timeout_sec=5.0, countdown_sec=4.0),
        )
        self.assertFalse(lock.config.enabled)
        frame = np.zeros((32, 32, 3), dtype=np.uint8)

        # Requires Gesture OS active & explicit opt-in
        lock.set_enabled(True)
        present_flag[0] = False
        lock.process_frame(frame, now=1.0)
        self.assertFalse(lock.countdown_active)  # OS disabled

        dispatcher.enable()
        lock.process_frame(frame, now=10.0)
        lock.process_frame(frame, now=16.5)  # 1s grace + 5s timeout elapsed -> countdown starts
        self.assertTrue(lock.countdown_active)

        # Presence returns -> cancels countdown
        present_flag[0] = True
        lock.process_frame(frame, now=17.0)
        self.assertFalse(lock.countdown_active)
        self.assertEqual(locked, [])

        # Absence again -> countdown -> manual cancel
        present_flag[0] = False
        lock.process_frame(frame, now=20.0)
        lock.process_frame(frame, now=26.5)
        self.assertTrue(lock.countdown_active)
        lock.cancel_countdown("manual_cancel")
        self.assertFalse(lock.countdown_active)

        # Absence -> countdown -> expires -> locks
        present_flag[0] = True
        lock.process_frame(frame, now=30.0)
        present_flag[0] = False
        lock.process_frame(frame, now=31.0)
        lock.process_frame(frame, now=37.5)
        lock.process_frame(frame, now=42.0)
        self.assertEqual(locked, [True])

    def test_api_routes_for_phases_1_to_5(self):
        app = create_app(CommandCenterService())
        token = app.state.auth.token
        client = TestClient(app, headers={"Authorization": f"Bearer {token}"})

        self.assertEqual(client.get("/api/gesture-os/modes").status_code, 200)
        self.assertEqual(client.get("/api/gesture-os/wheel").status_code, 200)
        self.assertEqual(client.put("/api/gesture-os/wheel", json={"main_ring": []}).status_code, 400)
        self.assertEqual(client.get("/api/gesture-os/feedback-badge").status_code, 200)
        self.assertEqual(client.get("/api/isl/captions/state").status_code, 200)
        self.assertEqual(client.get("/api/security/auto-lock").status_code, 200)
        self.assertFalse(client.get("/api/security/auto-lock").json()["enabled"])
