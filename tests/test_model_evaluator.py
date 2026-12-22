"""Unit tests for the Model Evaluation Engine."""

import tempfile
import unittest
from pathlib import Path

from src.custom_gestures import (
    CustomModelTrainer,
    ModelEvaluator,
    TrainingAlgorithm,
    TrainingConfig,
)
from tests.test_model_trainer import _synthetic_split


class TestModelEvaluator(unittest.TestCase):
    """Tests for confusion matrix, per-class metrics, comparison, and report saving."""

    def test_evaluate_compare_and_save_report(self) -> None:
        split = _synthetic_split(n_per_class=15)
        with tempfile.TemporaryDirectory() as tmp:
            trainer = CustomModelTrainer(models_dir=tmp)
            evaluator = ModelEvaluator()

            rf_art = trainer.train(
                split, "m_rf", TrainingConfig(TrainingAlgorithm.RANDOM_FOREST)
            )
            knn_art = trainer.train(
                split, "m_knn", TrainingConfig(TrainingAlgorithm.KNN_COSINE)
            )

            rf_rep = evaluator.evaluate(rf_art, split)
            knn_rep = evaluator.evaluate(knn_art, split)

            self.assertIsNotNone(rf_rep.test_metrics)
            self.assertEqual(len(rf_rep.test_metrics.confusion_matrix), 2)
            self.assertEqual(len(rf_rep.test_metrics.per_class), 2)
            self.assertGreaterEqual(rf_rep.test_metrics.accuracy, 0.8)

            ranked = evaluator.compare_models([rf_rep, knn_rep])
            self.assertEqual(len(ranked), 2)

            report_file = evaluator.save_report(
                rf_rep, str(Path(tmp) / "reports" / "rf_eval.json")
            )
            self.assertTrue(report_file.exists())


if __name__ == "__main__":
    unittest.main()
