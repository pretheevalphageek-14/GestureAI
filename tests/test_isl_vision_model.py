"""Tests for the upstream ISL-Vision input contract and safe inference behavior."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.isl.isl_vision_model import (
    FEATURE_COUNT,
    ISLVisionLoadError,
    ISLVisionModel,
    build_isl_vision_features,
)
from src.tracking.landmark_tracker import HandLandmarks, LandmarkPoint, TrackedHandsFrame


def _hand(label: str, base: float) -> HandLandmarks:
    points = tuple(
        LandmarkPoint(i, base + i / 1000, 0.2, -0.1, i, i) for i in range(21)
    )
    return HandLandmarks(0, label, 0.99, points)


class TestISLVisionAdapter(unittest.TestCase):
    def test_official_checkpoint_loads_and_runs_real_inference(self):
        recognizer = ISLVisionModel()
        recognizer.load()
        prediction = recognizer.predict(TrackedHandsFrame((_hand("Left", 0.2),)))
        self.assertIn(prediction.status, {"STABILIZING", "PREDICTED", "UNCERTAIN"})
        self.assertGreaterEqual(prediction.inference_latency_ms, 0.0)

    def test_upstream_127_feature_order_and_absent_slot(self):
        frame = TrackedHandsFrame((_hand("Right", 0.7), _hand("Left", 0.1)))
        features = build_isl_vision_features(frame)
        self.assertEqual(features.shape, (1, FEATURE_COUNT))
        self.assertEqual(features[0, 0], 1.0)
        self.assertAlmostEqual(features[0, 1], 0.1)
        self.assertAlmostEqual(features[0, 64], 0.7)

        single = build_isl_vision_features(TrackedHandsFrame((_hand("Right", 0.4),)))
        self.assertEqual(single[0, 0], 0.0)
        self.assertTrue(np.all(single[0, 64:] == -1.0))

    def test_no_hand_returns_unknown_without_calling_model(self):
        result = ISLVisionModel().predict(TrackedHandsFrame(()))
        self.assertEqual(result.letter, "UNKNOWN")
        self.assertEqual(result.status, "NO_HAND")

    def test_checksum_mismatch_fails_before_framework_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model_metadata.json").write_text(
                '{"checkpoint_filename":"weights.keras","scaler_filename":"scaler.pkl",'
                '"checkpoint_sha256":"bad","scaler_sha256":"bad"}',
                encoding="utf-8",
            )
            (root / "weights.keras").write_bytes(b"tampered checkpoint")
            (root / "scaler.pkl").write_bytes(b"tampered scaler")
            with self.assertRaisesRegex(ISLVisionLoadError, "SHA-256 mismatch"):
                ISLVisionModel(root).load()

    def test_stable_prediction_is_reported_after_three_matching_frames(self):
        class Scaler:
            def transform(self, values):
                self.received = values
                return values

        class Model:
            def predict(self, values, verbose=0):
                probabilities = np.zeros((1, 26), dtype=np.float32)
                probabilities[0, 2] = 0.95
                return probabilities

        recognizer = ISLVisionModel(min_confidence=0.5)
        recognizer.model = Model()
        recognizer.scaler = Scaler()
        frame = TrackedHandsFrame((_hand("Left", 0.3),))
        first, second, third = [recognizer.predict(frame) for _ in range(3)]
        self.assertEqual(first.status, "STABILIZING")
        self.assertEqual(second.status, "STABILIZING")
        self.assertEqual(third.status, "PREDICTED")
        self.assertEqual(recognizer.scaler.received.shape, (1, 127))

    def test_low_confidence_is_unknown(self):
        class Scaler:
            def transform(self, values):
                return values

        class Model:
            def predict(self, values, verbose=0):
                return np.full((1, 26), 1 / 26, dtype=np.float32)

        recognizer = ISLVisionModel(min_confidence=0.55)
        recognizer.model = Model()
        recognizer.scaler = Scaler()
        result = recognizer.predict(TrackedHandsFrame((_hand("Left", 0.2),)))
        self.assertEqual(result.letter, "UNKNOWN")
        self.assertEqual(result.status, "UNCERTAIN")


if __name__ == "__main__":
    unittest.main()
