"""Unit tests for the Dataset Collection Engine."""

import tempfile
import unittest
from pathlib import Path

from src.custom_gestures import (
    DatasetCollector,
    DuplicateSampleError,
    InvalidSampleError,
    RecordedFrame,
    RecordedSample,
)


def _sample(
    sample_id: str = "smp_1",
    label: str = "Snap",
    offset: float = 0.0,
    is_valid: bool = True,
    dual: bool = False,
) -> RecordedSample:
    pts_l = tuple((0.1 + offset + i * 0.01, 0.2, 0.0) for i in range(21))
    pts_r = tuple((0.7 + offset + i * 0.01, 0.2, 0.0) for i in range(21)) if dual else None
    frames = tuple(
        RecordedFrame(
            timestamp=i * 0.1,
            left_landmarks=pts_l,
            right_landmarks=pts_r,
            hands_detected=2 if dual else 1,
            inter_hand_distance=0.6 if dual else None,
        )
        for i in range(5)
    )
    return RecordedSample(
        sample_id=sample_id,
        gesture_id="gst_1",
        gesture_name=label,
        category="static_dual_hand" if dual else "static_single_hand",
        handedness="both" if dual else "left",
        session_id="ses_1",
        frames=frames,
        duration_sec=0.5,
        is_valid=is_valid,
        rejection_reason=None if is_valid else "missing hand",
    )


class TestDatasetCollector(unittest.TestCase):
    """Tests for dataset persistence, quality checks, deduplication, and export/import."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.collector = DatasetCollector(
            datasets_dir=str(self.root / "datasets"),
            db_path=str(self.root / "studio.db"),
            dataset_name="test_ds",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_add_load_and_version_increment(self) -> None:
        v0 = self.collector.get_version()
        rec = self.collector.add_sample(_sample("smp_a", dual=True))
        self.assertEqual(rec.hand_mode, "dual_hand")
        self.assertEqual(self.collector.get_version(), v0 + 1)

        arrays = self.collector.load_sample_arrays("smp_a")
        self.assertEqual(arrays["left"].shape, (5, 21, 3))
        self.assertEqual(arrays["right"].shape, (5, 21, 3))

    def test_invalid_and_duplicate_samples_rejected(self) -> None:
        with self.assertRaises(InvalidSampleError):
            self.collector.add_sample(_sample("smp_bad", is_valid=False))

        self.collector.add_sample(_sample("smp_1", offset=0.0))
        with self.assertRaises(DuplicateSampleError):
            self.collector.add_sample(_sample("smp_2", offset=0.0))

    def test_readiness_and_export_import_backup(self) -> None:
        self.collector.add_sample(_sample("smp_1", offset=0.01))
        self.collector.add_sample(_sample("smp_2", offset=0.02))
        readiness = self.collector.check_readiness(min_samples_per_gesture=5)
        self.assertFalse(readiness["is_ready"])
        self.assertIn("Snap", readiness["insufficient_classes"])

        backup_zip = self.collector.backup_dataset()
        self.assertTrue(backup_zip.exists())

        target = DatasetCollector(
            datasets_dir=str(self.root / "datasets"),
            db_path=str(self.root / "studio.db"),
            dataset_name="imported_ds",
        )
        imported_count = target.import_dataset(str(backup_zip))
        self.assertEqual(imported_count, 2)
        self.assertEqual(len(target.list_samples()), 2)


if __name__ == "__main__":
    unittest.main()
