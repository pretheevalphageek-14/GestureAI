"""Unit tests for the Custom ISL Sign Dataset module."""

import tempfile
import unittest
from pathlib import Path

from src.custom_gestures import RecordingConfig
from src.isl import (
    ISLDatasetManager,
    SignCategory,
    SignDefinition,
    SignHandMode,
    SignMotionType,
)
from src.recognition.finger_detector import FINGER_NAMES
from src.tracking import TrackedHandsFrame
from tests.test_finger_detector import _build_synthetic_hand


class TestISLDatasetManager(unittest.TestCase):
    """Tests for dual-hand ISL recording, persistence, versioning, and export/import."""

    def test_record_save_review_delete_and_export_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = ISLDatasetManager(
                datasets_dir=str(root / "datasets"),
                db_path=str(root / "isl.db"),
                dataset_name="isl_v1",
            )
            sign = SignDefinition(
                "isl_a",
                "A",
                SignCategory.ALPHABET,
                SignHandMode.DUAL_HAND,
                SignMotionType.STATIC,
            )
            rec = mgr.create_recorder(
                sign, RecordingConfig(sample_duration_sec=0.3, min_frames_static=2)
            )
            rec.start_recording(timestamp=0.0)
            frame = TrackedHandsFrame(
                hands=(
                    _build_synthetic_hand("Left", 0, FINGER_NAMES),
                    _build_synthetic_hand("Right", 1, FINGER_NAMES),
                )
            )
            sample = None
            for i in range(1, 5):
                s = rec.process_frame(frame, timestamp=i * 0.1)
                if s is not None:
                    sample = s
                    break

            self.assertIsNotNone(sample)
            saved = mgr.save_sample(sample)
            self.assertEqual(saved.gesture_label, "A")
            self.assertEqual(saved.hand_mode, "dual_hand")
            self.assertEqual(len(mgr.review_samples("A")), 1)

            zip_path = mgr.export_dataset(str(root / "isl_export.zip"))
            self.assertTrue(Path(zip_path).exists())
            self.assertTrue(mgr.delete_sample(saved.sample_id, "cleanup"))
            self.assertEqual(len(mgr.review_samples()), 0)

            imported = mgr.import_dataset(zip_path)
            self.assertEqual(imported, 1)


if __name__ == "__main__":
    unittest.main()
