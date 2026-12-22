"""Unit tests for Calibration and Personalization."""

import tempfile
import unittest

from src.gesture_os import (
    CalibrationManager,
    ClickController,
    NullClickBackend,
    NullMouseBackend,
    NullScrollBackend,
    ScrollController,
    UserProfile,
    VirtualMouse,
)
from tests.test_click_controller import _pinch_frame


class TestCalibrationManager(unittest.TestCase):
    """Tests for screen/hand calibration, profile save/load, and controller apply."""

    def test_screen_and_hand_calibration_save_load_apply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = CalibrationManager(profiles_dir=tmp)
            bounds = mgr.calibrate_screen_bounds((0.20, 0.20), (0.80, 0.80), margin=0.0)
            self.assertEqual(bounds, (0.20, 0.20, 0.80, 0.80))

            pinched = _pinch_frame(pinch_index=True).hands[0]
            opened = _pinch_frame(pinch_index=False).hands[0]
            thresh = mgr.calibrate_pinch_threshold([pinched], [opened])
            self.assertGreater(thresh, 0.15)
            self.assertLess(thresh, 0.55)

            prof = UserProfile(
                profile_name="Pretheev",
                active_hand="Left",
                x_min=bounds[0],
                y_min=bounds[1],
                x_max=bounds[2],
                y_max=bounds[3],
                cursor_sensitivity=1.4,
                pinch_threshold=thresh,
                scroll_speed=1500.0,
            )
            mgr.save_profile(prof)
            loaded = mgr.load_profile("Pretheev")
            self.assertEqual(loaded.active_hand, "Left")
            self.assertEqual(loaded.cursor_sensitivity, 1.4)

            vm = VirtualMouse(backend=NullMouseBackend())
            cc = ClickController(backend=NullClickBackend())
            sc = ScrollController(backend=NullScrollBackend())
            mgr.apply_profile(loaded, vm, cc, sc)
            self.assertEqual(vm.config.active_hand, "Left")
            self.assertEqual(cc.config.pinch_threshold, thresh)
            self.assertEqual(sc.config.scroll_speed, 1500.0)


if __name__ == "__main__":
    unittest.main()
