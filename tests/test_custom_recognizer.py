"""End-to-end tests for CustomGestureRecognizer and Phase 2 integration."""

import tempfile
import unittest
from pathlib import Path

from src.custom_gestures import (
    CustomGestureRecognizer,
    CustomModelTrainer,
    DatasetCollector,
    DatasetPreprocessor,
    ModelRegistry,
    TrainingAlgorithm,
    TrainingConfig,
)
from src.recognition import UnifiedGestureClassifier
from src.tracking import TrackedHandsFrame
from tests.test_finger_detector import _build_synthetic_hand
from tests.test_preprocessing import _make_sample


class TestCustomGestureRecognizer(unittest.TestCase):
    """Tests for real-time custom inference, model switching, and Phase 2 merge."""

    def test_end_to_end_single_hand_static_recognition_and_phase2_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = str(root / "studio.db")
            col = DatasetCollector(
                datasets_dir=str(root / "datasets"), db_path=db, dataset_name="e2e"
            )
            # Two distinct single-hand static poses: index-only vs pinky-only
            for s in range(4):
                col.add_sample(
                    _make_sample(f"i_{s}", "CustomIndex", f"ses_{s}", offset=0.0 + s * 0.002)
                )
                col.add_sample(
                    _make_sample(f"p_{s}", "CustomPinky", f"ses_{s}", offset=0.35 + s * 0.002)
                )

            prep = DatasetPreprocessor()
            split = prep.prepare_dataset(col)

            trainer = CustomModelTrainer(models_dir=str(root / "models"))
            art = trainer.train(
                split,
                "single_static_rf",
                TrainingConfig(
                    algorithm=TrainingAlgorithm.RANDOM_FOREST,
                    gesture_type="static",
                    hand_mode="single_hand",
                ),
            )

            registry = ModelRegistry(db_path=db, models_dir=str(root / "models"))
            registry.register_model(art, "e2e", activate=True)

            custom_rec = CustomGestureRecognizer(registry, confidence_threshold=0.5)
            self.assertEqual(custom_rec.refresh_active_models(), 1)

            # Test inference with matching pose
            left = _build_synthetic_hand("Left", extended_fingers=("index",))
            frame = TrackedHandsFrame(hands=(left,))
            custom_out = custom_rec.predict(frame)
            self.assertTrue(custom_out.active)
            self.assertIsNotNone(custom_out.left)

            # Verify Phase 2 merge preserves Phase 2 when custom is disabled
            phase2 = UnifiedGestureClassifier().classify(frame, timestamp=0.1)
            custom_rec.set_enabled(False)
            disabled_out = custom_rec.predict(frame)
            merged_disabled = custom_rec.merge_with_phase2(phase2, disabled_out)
            self.assertEqual(merged_disabled.left_hand.gesture, "pointing")

    def test_dual_hand_static_custom_recognition(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = str(root / "studio.db")
            col = DatasetCollector(
                datasets_dir=str(root / "datasets"), db_path=db, dataset_name="dual_e2e"
            )
            for s in range(4):
                col.add_sample(
                    _make_sample(f"da_{s}", "DualPoseA", f"ses_{s}", dual=True, offset=0.0 + s * 0.002)
                )
                col.add_sample(
                    _make_sample(f"db_{s}", "DualPoseB", f"ses_{s}", dual=True, offset=0.35 + s * 0.002)
                )

            split = DatasetPreprocessor().prepare_dataset(col)
            trainer = CustomModelTrainer(models_dir=str(root / "models"))
            art = trainer.train(
                split,
                "dual_static_rf",
                TrainingConfig(gesture_type="static", hand_mode="dual_hand"),
            )
            registry = ModelRegistry(db_path=db, models_dir=str(root / "models"))
            registry.register_model(art, "dual_e2e", activate=True)

            rec = CustomGestureRecognizer(registry, confidence_threshold=0.5)
            rec.refresh_active_models()

            frame = TrackedHandsFrame(
                hands=(
                    _build_synthetic_hand("Left", 0, ("index",)),
                    _build_synthetic_hand("Right", 1, ("index",)),
                )
            )
            out = rec.predict(frame)
            self.assertIsNotNone(out.dual_hand)
            self.assertEqual(out.dual_hand.hand_mode, "dual_hand")


if __name__ == "__main__":
    unittest.main()
