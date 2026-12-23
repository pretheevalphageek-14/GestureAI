"""Unit tests for ISL Dynamic Sign Recognition."""

import unittest

import numpy as np

from src.isl import (
    DynamicSignRecognizer,
    ISLRecognitionEngine,
    dtw_distance,
    register_isl_dynamic_signs,
)
from src.tracking import TrackedHandsFrame
from tests.test_dynamic_gesture import _shifted_hand


class TestDynamicSignRecognizer(unittest.TestCase):
    """Tests for DTW matching, motion segmentation, and baseline dynamic ISL signs."""

    def test_dtw_distance_identical_vs_different(self) -> None:
        a = np.linspace(0.0, 1.0, 20).reshape(10, 2)
        b = np.linspace(0.0, 1.0, 20).reshape(10, 2)
        c = np.linspace(1.0, 0.0, 20).reshape(10, 2)
        self.assertAlmostEqual(dtw_distance(a, b), 0.0, places=5)
        self.assertGreater(dtw_distance(a, c), 0.2)

    def test_wave_maps_to_hello_and_dtw_segment_triggers(self) -> None:
        engine = ISLRecognitionEngine()
        register_isl_dynamic_signs(engine.registry)
        dyn = DynamicSignRecognizer(min_confidence=0.65, cooldown_sec=0.5)
        engine.register_classifier("dynamic_isl", dyn)

        wave_xs = [0.0, 0.06, 0.12, 0.06, 0.0, -0.06, -0.12, -0.06, 0.0, 0.06, 0.12]
        seen = []
        for i, dx in enumerate(wave_xs):
            res = dyn.predict(
                TrackedHandsFrame(hands=(_shifted_hand("Right", dx=dx),)),
                {"single": np.zeros((63,), dtype=np.float32), "dual": None},
                timestamp=i * 0.05,
            )
            if res is not None:
                seen.append(res[0])
        self.assertIn("HELLO", seen)


if __name__ == "__main__":
    unittest.main()
