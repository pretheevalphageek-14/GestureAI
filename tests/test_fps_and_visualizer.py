"""Unit tests for FPSCounter and HandVisualizer."""

import unittest
from types import SimpleNamespace

import numpy as np

from src.tracking import LANDMARKS_PER_HAND, LandmarkTracker
from src.utils import FPSCounter
from src.vision import DetectedHand, HandVisualizer


def _make_raw_landmarks(x_offset: float) -> SimpleNamespace:
    points = [
        SimpleNamespace(
            x=x_offset + (idx % 5) * 0.03,
            y=0.3 + (idx // 5) * 0.08,
            z=0.0,
        )
        for idx in range(LANDMARKS_PER_HAND)
    ]
    return SimpleNamespace(landmark=points)


class TestFPSCounter(unittest.TestCase):
    """Tests for smoothed FPS calculation."""

    def test_invalid_window_size_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            FPSCounter(window_size=0)

    def test_fps_calculation_with_deterministic_clock(self) -> None:
        timestamps = iter([0.0, 0.05, 0.10, 0.15])  # 20 FPS (50 ms per frame)
        counter = FPSCounter(window_size=5, clock=lambda: next(timestamps))

        self.assertEqual(counter.tick(), 0.0)
        self.assertAlmostEqual(counter.tick(), 20.0, places=3)
        self.assertAlmostEqual(counter.tick(), 20.0, places=3)
        self.assertAlmostEqual(counter.tick(), 20.0, places=3)


class TestHandVisualizer(unittest.TestCase):
    """Tests for rendering 0, 1, and 2 hands with HUD."""

    def test_render_dual_hands_does_not_mutate_input_and_preserves_shape(self) -> None:
        tracker = LandmarkTracker()
        detected = [
            DetectedHand(0, "Left", 0.95, _make_raw_landmarks(0.2)),
            DetectedHand(1, "Right", 0.91, _make_raw_landmarks(0.6)),
        ]
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        tracked = tracker.extract(detected, frame_width=640, frame_height=480)

        visualizer = HandVisualizer()
        rendered = visualizer.render(frame, tracked, fps=30.0, camera_status="CONNECTED")

        self.assertEqual(rendered.shape, frame.shape)
        self.assertEqual(rendered.dtype, np.uint8)
        # Input frame must remain unmodified (all zeros)
        self.assertEqual(int(frame.sum()), 0)
        # Rendered frame must contain drawn pixels (skeleton + HUD)
        self.assertGreater(int(rendered.sum()), 0)


if __name__ == "__main__":
    unittest.main()
