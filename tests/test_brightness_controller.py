"""Unit tests for the Brightness Control module."""

import unittest
from typing import Optional

from src.gesture_os import (
    BrightnessConfig,
    BrightnessController,
    NullBrightnessBackend,
)
from tests.test_volume_controller import _pinch_spread_frame


class _MockBrightnessBackend:
    def __init__(self, initial: int = 50) -> None:
        self.level = initial

    def is_supported(self) -> bool:
        return True

    def get_brightness(self) -> Optional[int]:
        return self.level

    def set_brightness(self, level: int) -> bool:
        self.level = level
        return True


class TestBrightnessController(unittest.TestCase):
    """Tests for step, continuous, and unsupported hardware graceful fallback."""

    def test_step_and_continuous_brightness_adjustment(self) -> None:
        backend = _MockBrightnessBackend(50)
        ctrl = BrightnessController(BrightnessConfig(step_size=15), backend=backend)

        self.assertTrue(ctrl.is_supported())
        self.assertEqual(ctrl.increase(), 65)
        self.assertEqual(ctrl.decrease(25), 40)

        lvl = ctrl.update_continuous_from_frame(_pinch_spread_frame(0.20))
        self.assertIsNotNone(lvl)
        self.assertGreater(backend.level, 50)

    def test_unsupported_hardware_fails_gracefully(self) -> None:
        ctrl = BrightnessController(backend=NullBrightnessBackend())
        self.assertFalse(ctrl.is_supported())
        self.assertIsNone(ctrl.increase())
        self.assertIsNone(ctrl.decrease())
        self.assertIsNone(ctrl.update_continuous_from_frame(_pinch_spread_frame(0.20)))


if __name__ == "__main__":
    unittest.main()
