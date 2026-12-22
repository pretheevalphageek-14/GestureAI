"""Unit tests for the Custom Gesture Creation System."""

import tempfile
import unittest
from pathlib import Path

from src.custom_gestures import (
    CustomGestureManager,
    DuplicateGestureError,
    GestureCategory,
    GestureNotFoundError,
    HandednessRequirement,
    TrainingStatus,
)


class TestCustomGestureManager(unittest.TestCase):
    """Tests for creating, editing, deleting, and validating custom gestures."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self._tmp.name) / "test_studio.db")
        self.manager = CustomGestureManager(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_create_all_four_categories_and_list(self) -> None:
        g1 = self.manager.create_gesture(
            "Snap", GestureCategory.STATIC_SINGLE_HAND, "Thumb-middle snap"
        )
        g2 = self.manager.create_gesture(
            "Flick Left",
            GestureCategory.DYNAMIC_SINGLE_HAND,
            handedness=HandednessRequirement.LEFT,
        )
        g3 = self.manager.create_gesture("Heart", GestureCategory.STATIC_DUAL_HAND)
        g4 = self.manager.create_gesture("Clap Zoom", GestureCategory.DYNAMIC_DUAL_HAND)

        self.assertEqual(g1.handedness, HandednessRequirement.EITHER)
        self.assertEqual(g2.handedness, HandednessRequirement.LEFT)
        self.assertEqual(g3.handedness, HandednessRequirement.BOTH)
        self.assertEqual(g4.handedness, HandednessRequirement.BOTH)
        self.assertEqual(len(self.manager.list_gestures()), 4)
        self.assertEqual(
            len(self.manager.list_gestures(GestureCategory.STATIC_DUAL_HAND)), 1
        )

    def test_duplicate_name_and_duplicate_id_rejected(self) -> None:
        self.manager.create_gesture(
            "Custom Wave", GestureCategory.DYNAMIC_SINGLE_HAND, gesture_id="gst_001"
        )
        with self.assertRaises(DuplicateGestureError):
            self.manager.create_gesture(
                "custom wave", GestureCategory.STATIC_SINGLE_HAND
            )
        with self.assertRaises(DuplicateGestureError):
            self.manager.create_gesture(
                "Another Gesture", GestureCategory.STATIC_SINGLE_HAND, gesture_id="gst_001"
            )

    def test_invalid_metadata_and_handedness_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.manager.create_gesture("   ", GestureCategory.STATIC_SINGLE_HAND)
        with self.assertRaises(ValueError):
            self.manager.create_gesture(
                "Dual Left Invalid",
                GestureCategory.STATIC_DUAL_HAND,
                handedness=HandednessRequirement.LEFT,
            )
        with self.assertRaises(ValueError):
            self.manager.create_gesture(
                "Single Both Invalid",
                GestureCategory.STATIC_SINGLE_HAND,
                handedness=HandednessRequirement.BOTH,
            )

    def test_edit_and_delete_gesture(self) -> None:
        g = self.manager.create_gesture("Salute", GestureCategory.STATIC_SINGLE_HAND)
        updated = self.manager.update_gesture(
            g.gesture_id,
            name="Military Salute",
            description="Updated description",
            training_status=TrainingStatus.READY,
            dataset_ref="datasets/salute.npz",
            metadata={"samples_target": 50},
        )
        self.assertEqual(updated.name, "Military Salute")
        self.assertEqual(updated.version, 2)
        self.assertEqual(updated.training_status, TrainingStatus.READY)
        self.assertEqual(updated.metadata["samples_target"], 50)

        self.assertTrue(self.manager.delete_gesture(g.gesture_id))
        self.assertFalse(self.manager.delete_gesture(g.gesture_id))
        with self.assertRaises(GestureNotFoundError):
            self.manager.get_gesture(g.gesture_id)


if __name__ == "__main__":
    unittest.main()
