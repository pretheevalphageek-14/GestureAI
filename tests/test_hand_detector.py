"""Unit tests for the Dual-Hand Detection module."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from config.settings import HandDetectionConfig
from src.vision import DetectedHand, HandDetector


def _make_fake_handedness(label: str, score: float) -> SimpleNamespace:
    return SimpleNamespace(
        classification=[SimpleNamespace(label=label, score=score)]
    )


class TestHandDetector(unittest.TestCase):
    """Tests for dual-hand detection, pairing, and resource lifecycle."""

    def test_invalid_config_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            HandDetector(HandDetectionConfig(max_num_hands=3))
        with self.assertRaises(ValueError):
            HandDetector(HandDetectionConfig(min_detection_confidence=1.5))

    @patch("src.vision.hand_detector.mp.solutions.hands.Hands")
    def test_no_hands_returns_empty_list(self, mock_hands_cls: MagicMock) -> None:
        mock_hands = MagicMock()
        mock_hands.process.return_value = SimpleNamespace(
            multi_hand_landmarks=None, multi_handedness=None
        )
        mock_hands_cls.return_value = mock_hands

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with HandDetector() as detector:
            result = detector.detect(frame)

        self.assertEqual(result, [])
        mock_hands.close.assert_called_once()

    @patch("src.vision.hand_detector.mp.solutions.hands.Hands")
    def test_single_hand_detection(self, mock_hands_cls: MagicMock) -> None:
        lm_left = MagicMock(name="left_landmarks")
        mock_hands = MagicMock()
        mock_hands.process.return_value = SimpleNamespace(
            multi_hand_landmarks=[lm_left],
            multi_handedness=[_make_fake_handedness("Left", 0.96)],
        )
        mock_hands_cls.return_value = mock_hands

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with HandDetector() as detector:
            hands = detector.detect(frame)

        self.assertEqual(len(hands), 1)
        self.assertIsInstance(hands[0], DetectedHand)
        self.assertEqual(hands[0].handedness, "Left")
        self.assertAlmostEqual(hands[0].confidence, 0.96)
        self.assertIs(hands[0].raw_landmarks, lm_left)

    @patch("src.vision.hand_detector.mp.solutions.hands.Hands")
    def test_dual_hand_detection_preserves_independent_pairing(
        self, mock_hands_cls: MagicMock
    ) -> None:
        lm_left = MagicMock(name="left_landmarks")
        lm_right = MagicMock(name="right_landmarks")
        mock_hands = MagicMock()
        mock_hands.process.return_value = SimpleNamespace(
            multi_hand_landmarks=[lm_left, lm_right],
            multi_handedness=[
                _make_fake_handedness("Left", 0.94),
                _make_fake_handedness("Right", 0.98),
            ],
        )
        mock_hands_cls.return_value = mock_hands

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with HandDetector(HandDetectionConfig(max_num_hands=2)) as detector:
            hands = detector.detect(frame)

        self.assertEqual(len(hands), 2)
        self.assertEqual(hands[0].hand_index, 0)
        self.assertEqual(hands[0].handedness, "Left")
        self.assertIs(hands[0].raw_landmarks, lm_left)

        self.assertEqual(hands[1].hand_index, 1)
        self.assertEqual(hands[1].handedness, "Right")
        self.assertIs(hands[1].raw_landmarks, lm_right)

    def test_real_mediapipe_blank_frame_smoke_test(self) -> None:
        """Verify real MediaPipe Hands initializes with max_num_hands=2 and processes a frame."""
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        with HandDetector(HandDetectionConfig(max_num_hands=2)) as detector:
            hands = detector.detect(blank)
        self.assertEqual(hands, [])

    @patch("src.vision.hand_detector.mp.solutions.hands.Hands")
    def test_detect_after_close_raises_runtime_error(
        self, mock_hands_cls: MagicMock
    ) -> None:
        mock_hands_cls.return_value = MagicMock()
        detector = HandDetector()
        detector.close()
        with self.assertRaises(RuntimeError):
            detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
