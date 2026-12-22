"""Unit tests for the Custom Model Training Engine."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.custom_gestures import (
    CustomModelTrainer,
    DatasetSplit,
    TrainingAlgorithm,
    TrainingConfig,
    TrainingError,
)


def _synthetic_split(n_per_class: int = 12, feature_dim: int = 63) -> DatasetSplit:
    rng = np.random.default_rng(7)
    X_a = rng.normal(loc=0.0, scale=0.1, size=(n_per_class, feature_dim)).astype(np.float32)
    X_b = rng.normal(loc=1.5, scale=0.1, size=(n_per_class, feature_dim)).astype(np.float32)
    X = np.vstack([X_a, X_b])
    y = np.array([0] * n_per_class + [1] * n_per_class, dtype=np.int64)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]

    return DatasetSplit(
        X_train=X[:16],
        y_train=y[:16],
        X_val=X[16:20],
        y_val=y[16:20],
        X_test=X[20:],
        y_test=y[20:],
        label_to_index={"Snap": 0, "Heart": 1},
        index_to_label={0: "Snap", 1: "Heart"},
        split_by_session=True,
    )


class TestCustomModelTrainer(unittest.TestCase):
    """Tests for RF, SVM, KNN training, checksum validation, and error handling."""

    def test_train_and_load_all_algorithms(self) -> None:
        split = _synthetic_split()
        with tempfile.TemporaryDirectory() as tmp:
            trainer = CustomModelTrainer(models_dir=tmp)
            for algo in TrainingAlgorithm:
                stages = []
                artifact = trainer.train(
                    split,
                    model_name=f"test_{algo.value}",
                    config=TrainingConfig(algorithm=algo, random_seed=42),
                    progress_callback=lambda st, p: stages.append(st),
                )
                self.assertTrue(Path(artifact.model_path).exists())
                self.assertGreaterEqual(artifact.train_accuracy, 0.9)
                self.assertEqual(stages[-1], "completed")

                bundle = trainer.load_bundle(artifact.model_path, artifact.sha256)
                preds = bundle["estimator"].predict(split.X_test)
                self.assertEqual(len(preds), len(split.y_test))

    def test_checksum_mismatch_and_single_class_raise_training_error(self) -> None:
        split = _synthetic_split()
        with tempfile.TemporaryDirectory() as tmp:
            trainer = CustomModelTrainer(models_dir=tmp)
            artifact = trainer.train(split, model_name="chk_test")
            with self.assertRaises(TrainingError):
                trainer.load_bundle(artifact.model_path, expected_sha256="badhash")

            bad_split = DatasetSplit(
                X_train=split.X_train[:4],
                y_train=np.zeros((4,), dtype=np.int64),
                X_val=split.X_val,
                y_val=split.y_val,
                X_test=split.X_test,
                y_test=split.y_test,
                label_to_index={"Snap": 0},
                index_to_label={0: "Snap"},
                split_by_session=False,
            )
            with self.assertRaises(TrainingError):
                trainer.train(bad_split, model_name="single_class")


if __name__ == "__main__":
    unittest.main()
