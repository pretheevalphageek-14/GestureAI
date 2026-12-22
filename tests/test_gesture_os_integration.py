"""End-to-end integration tests for the Gesture OS Engine."""

import unittest

from config.settings import GestureOSConfig
from src.gesture_os import (
    GestureOSEngine,
    NullBrightnessBackend,
    NullClickBackend,
    NullDragBackend,
    NullKeyboardBackend,
    NullMediaBackend,
    NullMouseBackend,
    NullScrollBackend,
    NullVolumeBackend,
    NullWindowBackend,
    OSExecutionState,
    BrightnessController,
    ClickController,
    DragController,
    MediaController,
    ScrollController,
    VirtualKeyboard,
    VirtualMouse,
    VolumeController,
    WindowController,
)
from src.recognition import PredictionSmoother, UnifiedGestureClassifier
from src.tracking import TrackedHandsFrame
from tests.test_finger_detector import _build_synthetic_hand


class TestGestureOSIntegration(unittest.TestCase):
    """Tests full pipeline integration across all Gesture OS controllers."""

    def test_full_dual_hand_os_pipeline_with_safe_null_backends(self) -> None:
        engine = GestureOSEngine(
            config=GestureOSConfig(enabled_on_startup=False),
            virtual_mouse=VirtualMouse(backend=NullMouseBackend()),
            click_controller=ClickController(backend=NullClickBackend()),
            drag_controller=DragController(backend=NullDragBackend()),
            scroll_controller=ScrollController(backend=NullScrollBackend()),
            volume_controller=VolumeController(backend=NullVolumeBackend()),
            brightness_controller=BrightnessController(backend=NullBrightnessBackend()),
            media_controller=MediaController(backend=NullMediaBackend()),
            virtual_keyboard=VirtualKeyboard(backend=NullKeyboardBackend()),
            window_controller=WindowController(backend=NullWindowBackend()),
        )
        engine.dispatcher.add_mapping("peace_sign", "media_play_pause", cooldown_sec=0.0, debounce_sec=0.0)
        engine.shortcuts.register_shortcut("window_switch_app", combined_gesture="both_peace_signs", confirm_frames=1)

        classifier = UnifiedGestureClassifier()
        smoother = PredictionSmoother()
        frame = TrackedHandsFrame(
            hands=(
                _build_synthetic_hand("Left", 0, ("index", "middle")),
                _build_synthetic_hand("Right", 1, ("index", "middle")),
            )
        )

        # Disabled -> no cursor or actions
        stab = smoother.smooth(classifier.classify(frame, timestamp=0.1))
        rep_off = engine.process_frame(stab, frame)
        self.assertEqual(rep_off.state, OSExecutionState.DISABLED)
        self.assertIsNone(rep_off.cursor_pos)

        # Enable -> processes cursor, shortcuts, and actions cleanly
        engine.safety.master_enable()
        for i in range(3):
            stab = smoother.smooth(classifier.classify(frame, timestamp=0.2 + i * 0.05))
            rep_on = engine.process_frame(stab, frame)
        self.assertEqual(rep_on.state, OSExecutionState.ACTIVE)
        self.assertIsNotNone(rep_on.cursor_pos)
        self.assertGreaterEqual(rep_on.latency_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
