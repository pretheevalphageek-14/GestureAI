"""Unit tests for ISL Sign Recognition Model Training."""

import tempfile
import unittest
from pathlib import Path

from src.custom_gestures import TrainingAlgorithm
from src.isl import ISLDatasetManager, ISLModelTrainer
from tests.test_preprocessing import _make_sample


class TestISLModelTrainer(unittest.TestCase):
    """Tests for reproducible ISL model training, versioning, and loading."""

    def test_train_evaluate_and_register_dual_hand_isl_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = str(root / "isl.db")
            ds = ISLDatasetManager(
                datasets_dir=str(root / "datasets"),
                db_path=db,
                dataset_name="isl_alpha",
            )
            for s in range(4):
                ds.save_sample(
                    _make_sample(f"a_{s}", "A", f"ses_{s}", dual=True, offset=0.0 + s * 0.002)
                )
                ds.save_sample(
                    _make_sample(f"b_{s}", "B", f"ses_{s}", dual=True, offset=0.3 + s * 0.002)
                )

            trainer = ISLModelTrainer(models_dir=str(root / "models"), db_path=db)
            res = trainer.train(
                ds,
                model_name="isl_dual_ab",
                algorithm=TrainingAlgorithm.RANDOM_FOREST,
                gesture_type="static",
                hand_mode="dual_hand",
            )
            self.assertTrue(res.registry_record.is_active)
            self.assertTrue(res.split.split_by_session)
            self.assertIsNotNone(res.report.test_metrics)

            bundle = trainer.load_verified_bundle(res.artifact.model_id)
            self.assertEqual(bundle["hand_mode"], "dual_hand")


if __name__ == "__main__":
    unittest.main()
