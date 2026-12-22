"""Unit and integration tests for Gesture OS Core Architecture."""

import unittest

from config.settings import GestureOSConfig
from src.gesture_os import (
    GestureOSDispatcher,
    GestureOSError,
    OSExecutionState,
)
from src.recognition import (
    PredictionSmoother,
    UnifiedGestureClassifier,
)
from src.tracking import TrackedHandsFrame
from tests.test_finger_detector import _build_synthetic_hand
from tests.test_prediction_smoother import _hand_summary, _unified
from src.recognition import GestureEvent, StabilizedGestureOutput


def _stab(
    left_g: str | None = None,
    right_g: str | None = None,
    comb_g: str = "none",
    ts: float = 1.0,
    started: tuple[tuple[str, str], ...] = (),
) -> StabilizedGestureOutput:
    raw = _unified(
        ts,
        left=_hand_summary("Left", left_g) if left_g else None,
        right=_hand_summary("Right", right_g) if right_g else None,
        comb_name=comb_g,
        comb_conf=0.9 if comb_g != "none" else 0.0,
    )
    events = tuple(
        GestureEvent(target, g, "started", ts, 0.9) for target, g in started
    )
    return StabilizedGestureOutput(
        raw=raw,
        left_gesture=left_g,
        left_confidence=0.9 if left_g else 0.0,
        right_gesture=right_g,
        right_confidence=0.9 if right_g else 0.0,
        combined_gesture=comb_g,
        combined_confidence=0.9 if comb_g != "none" else 0.0,
        events=events,
    )


class TestGestureOSCore(unittest.TestCase):
    """Tests for dispatcher, registry, validation, cooldown/debounce, and emergency stop."""

    def test_disabled_and_emergency_stop_block_execution(self) -> None:
        disp = GestureOSDispatcher(GestureOSConfig(enabled_on_startup=False))
        triggered = []
        disp.registry.register("mock_click", lambda ctx: triggered.append(ctx.target) or "clicked")
        disp.add_mapping("pinch", "mock_click", target="Left")

        # Disabled by default -> no execution
        self.assertEqual(disp.process(_stab("pinch", ts=1.0, started=(("Left", "pinch"),))), [])
        self.assertEqual(triggered, [])

        # Enable -> executes
        disp.enable()
        res = disp.process(_stab("pinch", ts=1.0, started=(("Left", "pinch"),)))
        self.assertEqual(len(res), 1)
        self.assertTrue(res[0].executed)
        self.assertEqual(triggered, ["Left"])

        # Emergency stop notifies listeners and blocks enable() until reset
        stop_reasons = []
        disp.register_emergency_listener(lambda r: stop_reasons.append(r))
        disp.emergency_stop("panic")
        self.assertEqual(disp.state, OSExecutionState.EMERGENCY_STOPPED)
        self.assertEqual(stop_reasons, ["panic"])
        with self.assertRaises(GestureOSError):
            disp.enable()

        disp.reset_emergency_stop()
        self.assertEqual(disp.state, OSExecutionState.DISABLED)

    def test_unregistered_action_and_handler_exception_safety(self) -> None:
        disp = GestureOSDispatcher(GestureOSConfig(enabled_on_startup=True))
        with self.assertRaises(GestureOSError):
            disp.add_mapping("peace_sign", "nonexistent_action")

        def broken_handler(_ctx):
            raise RuntimeError("OS API failure")

        disp.registry.register("broken", broken_handler)
        disp.add_mapping("peace_sign", "broken", cooldown_sec=0.0, debounce_sec=0.0)
        res = disp.process(_stab("peace_sign", ts=1.0, started=(("Left", "peace_sign"),)))
        self.assertEqual(len(res), 1)
        self.assertFalse(res[0].executed)
        self.assertIn("Handler error", res[0].message)

    def test_dual_hand_end_to_end_pipeline_integration(self) -> None:
        classifier = UnifiedGestureClassifier()
        smoother = PredictionSmoother()
        disp = GestureOSDispatcher(GestureOSConfig(enabled_on_startup=True))

        seen = []
        disp.registry.register("left_act", lambda c: seen.append(("L", c.gesture_name)) or "ok")
        disp.registry.register("right_act", lambda c: seen.append(("R", c.gesture_name)) or "ok")
        disp.add_mapping("peace_sign", "left_act", target="Left", trigger_on="held", cooldown_sec=0.0, debounce_sec=0.0)
        disp.add_mapping("pointing", "right_act", target="Right", trigger_on="held", cooldown_sec=0.0, debounce_sec=0.0)

        frame = TrackedHandsFrame(
            hands=(
                _build_synthetic_hand("Left", 0, ("index", "middle")),
                _build_synthetic_hand("Right", 1, ("index",)),
            )
        )
        # Run 3 frames so PredictionSmoother confirms both gestures
        for i in range(3):
            stab = smoother.smooth(classifier.classify(frame, timestamp=i * 0.05))
            disp.process(stab, tracked_frame=frame)

        self.assertIn(("L", "peace_sign"), seen)
        self.assertIn(("R", "pointing"), seen)


if __name__ == "__main__":
    unittest.main()
