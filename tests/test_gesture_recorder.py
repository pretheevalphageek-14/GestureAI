"""Unit tests for the Gesture Recording Studio."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.custom_gestures import (
    CustomGestureManager,
    GestureCategory,
    GestureRecorder,
    HandednessRequirement,
    RecordingConfig,
    RecordingStatus,
)
from src.tracking import TrackedHandsFrame
from tests.test_finger_detector import _build_synthetic_hand


class TestGestureRecorder(unittest.TestCase):
    """Tests for single-hand, dual-hand, pause/resume, cancel, and quality checks."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.manager = CustomGestureManager(str(Path(self._tmp.name) / "studio.db"))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_single_hand_dynamic_recording_auto_completes(self) -> None:
        gesture = self.manager.create_gesture(
            "Snap",
            GestureCategory.DYNAMIC_SINGLE_HAND,
            handedness=HandednessRequirement.LEFT,
        )
        rec = GestureRecorder(
            gesture, RecordingConfig(sample_duration_sec=0.5, min_frames_dynamic=5)
        )
        rec.start_recording(timestamp=0.0)
        self.assertEqual(rec.status, RecordingStatus.RECORDING)

        left = _build_synthetic_hand("Left")
        completed = None
        for i in range(1, 7):
            sample = rec.process_frame(
                TrackedHandsFrame(hands=(left,)), timestamp=i * 0.1
            )
            if sample is not None:
                completed = sample
                break
        self.assertIsNotNone(completed)
        self.assertTrue(completed.is_valid)
        self.assertEqual(len(completed.frames), 5)
        self.assertEqual(rec.sample_count, 1)

    def test_dual_hand_recording_rejects_missing_second_hand(self) -> None:
        gesture = self.manager.create_gesture("Heart", GestureCategory.STATIC_DUAL_HAND)
        rec = GestureRecorder(
            gesture,
            RecordingConfig(
                sample_duration_sec=0.5, min_frames_static=3, max_missing_ratio=0.2
            ),
        )
        rec.start_recording(timestamp=0.0)
        only_left = _build_synthetic_hand("Left")
        for i in range(1, 6):
            sample = rec.process_frame(
                TrackedHandsFrame(hands=(only_left,)), timestamp=i * 0.1
            )
        self.assertIsNotNone(sample)
        self.assertFalse(sample.is_valid)
        self.assertIn("missing", sample.rejection_reason.lower())
        self.assertEqual(rec.sample_count, 0)

    def test_pause_resume_and_cancel_recording(self) -> None:
        gesture = self.manager.create_gesture("Salute", GestureCategory.STATIC_SINGLE_HAND)
        rec = GestureRecorder(gesture, RecordingConfig(sample_duration_sec=1.0))

        rec.start_recording(timestamp=0.0)
        rec.pause_recording(timestamp=0.2)
        self.assertEqual(rec.status, RecordingStatus.PAUSED)
        # Frames while paused are ignored
        self.assertIsNone(
            rec.process_frame(
                TrackedHandsFrame(hands=(_build_synthetic_hand("Right"),)), timestamp=0.5
            )
        )
        rec.resume_recording(timestamp=0.6)
        self.assertAlmostEqual(rec.elapsed_duration(timestamp=0.8), 0.4, places=3)

        rec.cancel_recording()
        self.assertEqual(rec.status, RecordingStatus.CANCELLED)
        self.assertEqual(rec.sample_count, 0)

    def test_preview_renders_without_mutating_input_frame(self) -> None:
        gesture = self.manager.create_gesture("Dual", GestureCategory.STATIC_DUAL_HAND)
        rec = GestureRecorder(gesture)
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        tracked = TrackedHandsFrame(
            hands=(_build_synthetic_hand("Left", 0), _build_synthetic_hand("Right", 1))
        )
        preview = rec.render_preview(blank, tracked, fps=30.0)
        self.assertEqual(preview.shape, blank.shape)
        self.assertEqual(int(blank.sum()), 0)
        self.assertGreater(int(preview.sum()), 0)


if __name__ == "__main__":
    unittest.main()
