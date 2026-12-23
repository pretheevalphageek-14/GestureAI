"""End-to-end tests for the Real-Time ISL Translation Interface."""

import unittest

import numpy as np

from src.isl import ISLTranslationPipeline, ISLTTSController
from src.recognition.finger_detector import FINGER_NAMES
from src.tracking import TrackedHandsFrame
from tests.test_finger_detector import _build_synthetic_hand
from tests.test_isl_tts import _MockTTSBackend


class TestISLTranslationInterface(unittest.TestCase):
    """Tests for real-time ISL pipeline, JSON payload, TTS confirm, and OpenCV render."""

    def test_end_to_end_translation_confirm_speak_and_render(self) -> None:
        tts_backend = _MockTTSBackend()
        pipeline = ISLTranslationPipeline(tts=ISLTTSController(backend=tts_backend))

        # Two-hand NAMASTE frames
        l_hand = _build_synthetic_hand("Left", 0, FINGER_NAMES)
        r_hand = _build_synthetic_hand("Right", 1, FINGER_NAMES)
        frame = TrackedHandsFrame(hands=(l_hand, r_hand))

        for i in range(3):
            payload = pipeline.process_frame(frame, timestamp=0.1 + i * 0.1)

        self.assertEqual(payload.status, "ACTIVE")
        self.assertEqual(payload.hands_detected, 2)
        self.assertEqual(payload.current_sign, "NAMASTE")
        self.assertIn("NAMASTE", payload.sentence_preview)
        self.assertIn("sentence_preview", payload.to_dict())

        confirmed = pipeline.confirm_and_speak()
        self.assertEqual(confirmed, "NAMASTE")
        self.assertEqual(tts_backend.spoken[0][0], "NAMASTE")

        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        rendered = pipeline.render_frame(blank, frame, payload, fps=30.0)
        self.assertEqual(rendered.shape, blank.shape)
        self.assertGreater(int(rendered.sum()), 0)


if __name__ == "__main__":
    unittest.main()
