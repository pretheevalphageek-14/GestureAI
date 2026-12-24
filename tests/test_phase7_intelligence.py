"""Unit & integration tests for Phase 7 Modules 2-6 (Part A)."""

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from config.settings import AppConfig, ISLConfig, StudioConfig
from src.api import create_app
from src.dashboard import CommandCenterService
from src.intelligence import (
    AdaptiveLearningEngine,
    GestureAutomationEngine,
    OptimizedPredictionEngine,
    OptimizerConfig,
    TwoHandIntelligenceEngine,
    benchmark_dict,
)
from src.recognition.gesture_classifier import HandGestureSummary, UnifiedGestureOutput
from src.recognition.two_hand_gesture import CombinedGestureResult
from src.tracking.landmark_tracker import HandLandmarks, LandmarkPoint, TrackedHandsFrame


def _hand_summary(gesture: str, conf: float = 0.85, side: str = "Right") -> HandGestureSummary:
    return HandGestureSummary(
        hand=side,
        finger_count=5,
        gesture=gesture,
        gesture_type="static",
        confidence=conf,
        finger_states={k: "extended" for k in ("thumb", "index", "middle", "ring", "pinky")},
        palm_facing="camera",
        static_gesture=gesture,
        dynamic_gesture="none",
    )


def _output(gesture: str, ts: float, conf: float = 0.85) -> UnifiedGestureOutput:
    r = _hand_summary(gesture, conf=conf)
    return UnifiedGestureOutput(
        timestamp=ts,
        hands_detected=1,
        combined_finger_count=5,
        left_hand=None,
        right_hand=r,
        combined_gesture=CombinedGestureResult(
            left_gesture=None,
            right_gesture=gesture,
            name="none",
            active_relations=(),
            relative_position=None,
            inter_hand_distance=None,
            detected=False,
            confidence=0.0,
        ),
        processing_time_ms=1.0,
    )


def _landmarks_hand(side: str, x_offset: float) -> HandLandmarks:
    pts = tuple(
        LandmarkPoint(
            landmark_id=i,
            x=x_offset + 0.01 * (i % 3),
            y=0.5,
            z=0.0,
            pixel_x=int((x_offset + 0.01 * (i % 3)) * 640),
            pixel_y=240,
        )
        for i in range(21)
    )
    return HandLandmarks(
        hand_index=0 if side == "Left" else 1,
        handedness=side,
        confidence=0.95,
        landmarks=pts,
    )


class TestPhase7PartAModules(unittest.TestCase):
    """Tests for Adaptive Learning, Prediction Optimizer, Benchmark, Two-Hand, Automation, and API."""

    def test_adaptive_learning_requires_opt_in_and_consent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = AdaptiveLearningEngine(str(Path(tmp) / "adapt.json"))
            with self.assertRaises(PermissionError):
                engine.record_explicit_correction("prof_default", "fist", "open_palm", consent_confirmed=False)
            with self.assertRaises(PermissionError):
                engine.record_explicit_correction("prof_default", "fist", "open_palm", consent_confirmed=True)

            engine.set_opt_in("prof_default", True)
            st = engine.record_explicit_correction(
                "prof_default", "closed_fist", "open_palm", consent_confirmed=True
            )
            self.assertEqual(st.correction_count, 1)
            self.assertLess(st.threshold_offsets["open_palm"], 0.0)
            self.assertGreater(st.threshold_offsets["closed_fist"], 0.0)

    def test_prediction_optimizer_hysteresis_suppresses_single_frame_flicker(self) -> None:
        opt = OptimizedPredictionEngine(OptimizerConfig(confirm_frames=2, duplicate_cooldown_sec=0.3))
        # Confirm open_palm over 2 frames
        opt.optimize(_output("open_palm", 1.0))
        res2 = opt.optimize(_output("open_palm", 1.05))
        assert res2.right_hand is not None
        self.assertEqual(res2.right_hand.gesture, "open_palm")

        # Single-frame flicker to closed_fist should be held at open_palm
        flicker = opt.optimize(_output("closed_fist", 1.10))
        assert flicker.right_hand is not None
        self.assertEqual(flicker.right_hand.gesture, "open_palm")

    def test_two_hand_intelligence_contextual_zoom_shortcut(self) -> None:
        th = TwoHandIntelligenceEngine(zoom_delta_threshold=0.02)
        f1 = TrackedHandsFrame(hands=(_landmarks_hand("Left", 0.35), _landmarks_hand("Right", 0.55)))
        f2 = TrackedHandsFrame(hands=(_landmarks_hand("Left", 0.25), _landmarks_hand("Right", 0.70)))
        th.analyze(f1, "pinch", "pinch")
        res2 = th.analyze(f2, "pinch", "pinch")
        self.assertTrue(res2.both_present)
        self.assertEqual(res2.motion_relation, "separating")
        self.assertEqual(res2.contextual_shortcut, "two_hand_zoom_in")

    def test_automation_engine_sequence_and_safety_allowlist(self) -> None:
        auto = GestureAutomationEngine()
        fired = []
        auto.register_callback("notify", lambda p: fired.append(p))

        with self.assertRaises(ValueError):
            auto.add_rule(name="bad", sequence=["a", "b"], action_type="shell_exec")

        auto.add_rule(
            name="Quick Notify",
            sequence=["open_palm", "closed_fist"],
            action_type="notify",
            action_param="ok",
        )
        self.assertEqual(auto.process_gesture("open_palm", 1.0), [])
        events = auto.process_gesture("closed_fist", 1.5)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].status, "executed")
        self.assertEqual(fired, ["ok"])

    def test_benchmark_and_intelligence_api_endpoints(self) -> None:
        bench = benchmark_dict(iterations=10)
        self.assertEqual(bench["iterations"], 10)
        self.assertGreater(bench["avg_latency_ms"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = AppConfig(
                studio=StudioConfig(str(root / "ds"), str(root / "m"), str(root / "s.db")),
                isl=ISLConfig(datasets_dir=str(root / "ids"), models_dir=str(root / "im"), db_path=str(root / "i.db")),
            )
            svc = CommandCenterService(cfg)
            app = create_app(svc)
            client = TestClient(app, headers={"Authorization": f"Bearer {app.state.auth.token}"})

            self.assertEqual(client.get("/api/intelligence/state").status_code, 200)
            self.assertEqual(
                client.post("/api/intelligence/adaptive/opt-in", json={"enabled": True}).status_code,
                200,
            )
            r_fb = client.post(
                "/api/intelligence/adaptive/feedback",
                json={"predicted_gesture": "fist", "corrected_gesture": "open_palm", "consent_confirmed": True},
            )
            self.assertEqual(r_fb.status_code, 200)
            self.assertEqual(r_fb.json()["adaptive_learning"]["correction_count"], 1)

            r_rule = client.post(
                "/api/intelligence/automation/rules",
                json={
                    "name": "Mode Toggle",
                    "sequence": ["open_palm", "peace_sign"],
                    "action_type": "notify",
                    "action_param": "hello",
                },
            )
            self.assertEqual(r_rule.status_code, 201)
            rid = r_rule.json()["rule_id"]
            self.assertEqual(client.delete(f"/api/intelligence/automation/rules/{rid}").status_code, 200)
            self.assertEqual(client.post("/api/intelligence/benchmark?iterations=10").status_code, 200)


if __name__ == "__main__":
    unittest.main()
