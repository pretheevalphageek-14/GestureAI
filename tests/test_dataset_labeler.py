"""Unit tests for Dataset Labeling and Management."""

import tempfile
import unittest
from pathlib import Path

from src.custom_gestures import (
    CustomGestureManager,
    DatasetCollector,
    DatasetLabeler,
    GestureCategory,
)
from tests.test_dataset_collector import _sample


class TestDatasetLabeler(unittest.TestCase):
    """Tests for relabeling, filtering, imbalance detection, and audit history."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.db = str(self.root / "studio.db")
        self.collector = DatasetCollector(
            datasets_dir=str(self.root / "datasets"),
            db_path=self.db,
            dataset_name="ds_label",
        )
        self.manager = CustomGestureManager(self.db)
        self.manager.create_gesture("Snap", GestureCategory.STATIC_SINGLE_HAND)
        self.manager.create_gesture("Heart", GestureCategory.STATIC_DUAL_HAND)
        self.labeler = DatasetLabeler(self.collector)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_relabel_rename_delete_and_history(self) -> None:
        self.collector.add_sample(_sample("s1", label="Snap", offset=0.01))
        self.collector.add_sample(_sample("s2", label="Snap", offset=0.02))
        self.collector.add_sample(_sample("s3", label="Wrong", offset=0.03))

        self.labeler.relabel_sample("s3", "Heart", reason="Fixed mislabel")
        self.assertEqual(self.collector.get_sample("s3").gesture_label, "Heart")

        renamed = self.labeler.rename_label("Snap", "FingerSnap", reason="Standardize")
        self.assertEqual(renamed, 2)

        self.assertTrue(self.labeler.delete_sample("s2", reason="Blurry"))
        self.assertEqual(len(self.collector.list_samples()), 2)

        history = self.labeler.get_annotation_history()
        self.assertEqual([h.action for h in history], ["relabel", "rename_label", "delete"])

    def test_filtering_imbalance_and_consistency(self) -> None:
        for i in range(4):
            self.collector.add_sample(_sample(f"s_{i}", label="Snap", offset=0.01 * i))
        self.collector.add_sample(_sample("h_0", label="Heart", offset=0.1, dual=True))

        dual_only = self.labeler.filter_samples(handedness="both")
        self.assertEqual(len(dual_only), 1)

        stats = self.labeler.get_statistics(imbalance_threshold=2.0)
        self.assertEqual(stats.imbalance_ratio, 4.0)
        self.assertTrue(len(stats.imbalance_warnings) > 0)

        check = self.labeler.validate_labels(self.manager)
        self.assertTrue(check["is_consistent"])


if __name__ == "__main__":
    unittest.main()
