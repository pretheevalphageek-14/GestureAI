"""Unit and integration tests for Phase 5 Module 1 — ISL Recognition Architecture."""

import unittest

from config.settings import ISLConfig
from src.isl import (
    ISLRecognitionEngine,
    ISLSignRegistry,
    SignCategory,
    SignDefinition,
    SignHandMode,
    SignMotionType,
)
from src.tracking import TrackedHandsFrame
from tests.test_finger_detector import _build_synthetic_hand


class _MockISLClassifier:
    def __init__(self, label: str, conf: float) -> None:
        self.label = label
        self.conf = conf

    def predict(self, tracked_frame, features):
        if features.get("dual") is not None:
            return (self.label, self.conf)
        return None


class TestISLArchitecture(unittest.TestCase):
    """Tests for ISLSignRegistry, feature extraction, unknown gating, and engine."""

    def test_sign_registry_prevents_duplicates(self) -> None:
        reg = ISLSignRegistry()
        reg.register(
            SignDefinition(
                "isl_a",
                "A",
                SignCategory.ALPHABET,
                SignHandMode.DUAL_HAND,
                SignMotionType.STATIC,
            )
        )
        with self.assertRaises(ValueError):
            reg.register(
                SignDefinition(
                    "isl_a",
                    "B",
                    SignCategory.ALPHABET,
                    SignHandMode.DUAL_HAND,
                    SignMotionType.STATIC,
                )
            )
        with self.assertRaises(ValueError):
            reg.register(
                SignDefinition(
                    "isl_a2",
                    "a",
                    SignCategory.ALPHABET,
                    SignHandMode.DUAL_HAND,
                    SignMotionType.STATIC,
                )
            )

    def test_engine_dual_hand_feature_extraction_and_unknown_gating(self) -> None:
        engine = ISLRecognitionEngine(ISLConfig(min_confidence=0.70))
        engine.registry.register(
            SignDefinition(
                "isl_b",
                "B",
                SignCategory.ALPHABET,
                SignHandMode.DUAL_HAND,
                SignMotionType.STATIC,
            )
        )
        engine.register_classifier("low", _MockISLClassifier("B", 0.45))

        dual_frame = TrackedHandsFrame(
            hands=(
                _build_synthetic_hand("Left", 0),
                _build_synthetic_hand("Right", 1),
            )
        )

        # Below min_confidence -> unknown
        res_low = engine.recognize(dual_frame, timestamp=0.1)
        self.assertTrue(res_low.is_unknown)
        self.assertFalse(res_low.detected)
        self.assertEqual(res_low.label, "unknown")

        # Above min_confidence -> recognized with registry metadata
        engine.register_classifier("high", _MockISLClassifier("B", 0.88))
        res_ok = engine.recognize(dual_frame, timestamp=0.2)
        self.assertTrue(res_ok.detected)
        self.assertFalse(res_ok.is_unknown)
        self.assertEqual(res_ok.sign_id, "isl_b")
        self.assertEqual(res_ok.category, SignCategory.ALPHABET)
        self.assertEqual(res_ok.hand_mode, SignHandMode.DUAL_HAND)


if __name__ == "__main__":
    unittest.main()
