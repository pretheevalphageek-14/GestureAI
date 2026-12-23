"""Unit tests for ISL Model Evaluation."""

import tempfile
import unittest
from pathlib import Path

from src.isl import ISLDatasetManager, ISLEvaluator, ISLModelTrainer
from tests.test_preprocessing import _make_sample


class TestISLEvaluator(unittest.TestCase):
    """Tests for offline per-sign evaluation and separate live-session metrics."""

    def test_evaluate_offline_and_live_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = str(root / "isl.db")
            ds = ISLDatasetManager(str(root / "datasets"), db, "eval_ds")
            for s in range(4):
                ds.save_sample(_make_sample(f"a_{s}", "A", f"ses_{s}", dual=True, offset=0.0 + s * 0.002))
                ds.save_sample(_make_sample(f"b_{s}", "B", f"ses_{s}", dual=True, offset=0.3 + s * 0.002))

            trainer = ISLModelTrainer(str(root / "models"), db)
            train_res = trainer.train(ds, "eval_ab", gesture_type="static", hand_mode="dual_hand")

            ev = ISLEvaluator()
            live = ev.evaluate_live_session(
                y_true=["A", "A", "B", "B"],
                y_pred=["A", "B", "B", "B"],
                latencies_ms=[0.4, 0.5, 0.4, 0.3],
            )
            self.assertEqual(live.accuracy, 0.75)
            self.assertEqual(live.per_sign_accuracy["A"], 0.5)
            self.assertEqual(live.per_sign_accuracy["B"], 1.0)

            summary = ev.evaluate_training_result(train_res, live_metrics=live)
            self.assertIn("A", summary.per_sign_test_accuracy)
            self.assertIsNotNone(summary.live_metrics)


if __name__ == "__main__":
    unittest.main()
