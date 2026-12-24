"""Unit and integration tests for the Phase 6 Command Center API."""

import tempfile
import unittest
from pathlib import Path

from unittest.mock import patch

from fastapi.testclient import TestClient

from config.settings import AppConfig, StudioConfig, ISLConfig
from src.api import create_app
from src.dashboard import CommandCenterService


def _authed_client(svc: CommandCenterService) -> TestClient:
    app = create_app(svc)
    return TestClient(app, headers={"Authorization": f"Bearer {app.state.auth.token}"})


class TestCommandCenterAPI(unittest.TestCase):
    """Tests for health, status, notifications, and emergency-stop endpoints."""

    def test_health_status_and_emergency_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = AppConfig(
                studio=StudioConfig(
                    datasets_dir=str(root / "ds"),
                    models_dir=str(root / "models"),
                    db_path=str(root / "studio.db"),
                ),
                isl=ISLConfig(
                    datasets_dir=str(root / "isl_ds"),
                    models_dir=str(root / "isl_models"),
                    db_path=str(root / "isl.db"),
                ),
            )
            svc = CommandCenterService(cfg)
            client = _authed_client(svc)

            r_health = client.get("/api/health")
            self.assertEqual(r_health.status_code, 200)
            self.assertEqual(r_health.json()["status"], "ok")

            r_status = client.get("/api/status")
            self.assertEqual(r_status.status_code, 200)
            data = r_status.json()
            self.assertEqual(data["camera_status"], "STOPPED")
            self.assertEqual(data["gesture_os"]["state"], "disabled")
            self.assertGreater(data["isl"]["registered_signs"], 0)

            r_estop = client.post("/api/emergency-stop")
            self.assertEqual(r_estop.status_code, 200)
            self.assertEqual(r_estop.json()["state"], "emergency_stopped")

            r_notifs = client.get("/api/notifications")
            self.assertGreaterEqual(len(r_notifs.json()["items"]), 2)

            r_mode = client.post("/api/mode", json={"mode": "isl"})
            self.assertEqual(r_mode.status_code, 200)
            self.assertEqual(r_mode.json()["active_mode"], "isl")

            r_bad_mode = client.post("/api/mode", json={"mode": "nonexistent"})
            self.assertEqual(r_bad_mode.status_code, 400)

            svc.record_telemetry(fps=29.8, latency_ms=14.2, hands_detected=2, current_gesture="open_palm")
            r_updated = client.get("/api/status").json()
            self.assertEqual(r_updated["fps"], 29.8)
            self.assertEqual(r_updated["hands_detected"], 2)
            self.assertEqual(len(r_updated["performance_history"]), 1)

    def test_live_recognition_controls_and_stream_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = AppConfig(
                studio=StudioConfig(
                    datasets_dir=str(root / "ds"),
                    models_dir=str(root / "models"),
                    db_path=str(root / "studio.db"),
                ),
                isl=ISLConfig(
                    datasets_dir=str(root / "isl_ds"),
                    models_dir=str(root / "isl_models"),
                    db_path=str(root / "isl.db"),
                ),
            )
            svc = CommandCenterService(cfg)
            client = _authed_client(svc)

            # Stream should reject cleanly when camera is stopped
            r_stream = client.get("/api/live/stream")
            self.assertEqual(r_stream.status_code, 409)

            with patch.object(svc.live_runner, "probe_cameras", return_value=[0, 1]):
                r_cams = client.get("/api/live/cameras")
                self.assertEqual(r_cams.status_code, 200)
                self.assertEqual(r_cams.json()["cameras"], [0, 1])

            with patch.object(svc.live_runner, "start") as mock_start:
                r_start = client.post("/api/live/start", json={"camera_index": 1, "mode": "recognition"})
                self.assertEqual(r_start.status_code, 200)
                mock_start.assert_called_once_with(camera_index=1)

            r_pause = client.post("/api/live/pause", json={"paused": True})
            self.assertEqual(r_pause.status_code, 200)
            self.assertTrue(r_pause.json()["paused"])

            r_stop = client.post("/api/live/stop")
            self.assertEqual(r_stop.status_code, 200)
            self.assertEqual(r_stop.json()["camera_status"], "STOPPED")

    def test_live_runner_loop_processes_frames_without_config_error(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = AppConfig(
                studio=StudioConfig(str(root / "ds"), str(root / "models"), str(root / "studio.db")),
                isl=ISLConfig(
                    datasets_dir=str(root / "isl_ds"),
                    models_dir=str(root / "isl_models"),
                    db_path=str(root / "isl.db"),
                ),
            )
            svc = CommandCenterService(cfg)
            dummy_frame = np.zeros((240, 320, 3), dtype=np.uint8)

            class _FakeCam:
                def __init__(self, *args, **kwargs):
                    self.calls = 0

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read_frame(self):
                    self.calls += 1
                    if self.calls > 2:
                        svc.live_runner._stop_event.set()
                    return dummy_frame

            class _FakeDet:
                def __init__(self, *args, **kwargs):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def detect(self, frame):
                    return []

            with (
                patch("src.dashboard.live_runner.Camera", _FakeCam),
                patch("src.dashboard.live_runner.HandDetector", _FakeDet),
            ):
                svc.live_runner._run_loop()

            self.assertIsNone(svc.camera_error)
            self.assertIsNotNone(svc.live_runner.get_latest_jpeg())

    def test_studio_crud_samples_and_recording_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = AppConfig(
                studio=StudioConfig(
                    datasets_dir=str(root / "ds"),
                    models_dir=str(root / "models"),
                    db_path=str(root / "studio.db"),
                ),
                isl=ISLConfig(
                    datasets_dir=str(root / "isl_ds"),
                    models_dir=str(root / "isl_models"),
                    db_path=str(root / "isl.db"),
                ),
            )
            svc = CommandCenterService(cfg)
            client = _authed_client(svc)

            # Create gesture
            r_create = client.post(
                "/api/studio/gestures",
                json={
                    "name": "studio_wave",
                    "category": "dynamic_single_hand",
                    "description": "Quick wave",
                    "handedness": "right",
                },
            )
            self.assertEqual(r_create.status_code, 201)
            gid = r_create.json()["gesture_id"]

            # Duplicate name should return 409
            r_dup = client.post(
                "/api/studio/gestures",
                json={"name": "studio_wave", "category": "static_single_hand"},
            )
            self.assertEqual(r_dup.status_code, 409)

            # List + filter
            r_list = client.get("/api/studio/gestures", params={"search": "wave"})
            self.assertEqual(r_list.status_code, 200)
            self.assertEqual(len(r_list.json()["items"]), 1)

            # Update
            r_upd = client.patch(
                f"/api/studio/gestures/{gid}",
                json={"description": "Updated wave"},
            )
            self.assertEqual(r_upd.status_code, 200)
            self.assertEqual(r_upd.json()["description"], "Updated wave")

            # Recording without live camera should return 409
            r_rec = client.post(
                "/api/studio/record/start",
                json={"gesture_id": gid, "duration_sec": 2.0},
            )
            self.assertEqual(r_rec.status_code, 409)

            # Samples list
            r_samples = client.get("/api/studio/samples")
            self.assertEqual(r_samples.status_code, 200)
            self.assertEqual(r_samples.json()["stats"]["total_samples"], 0)

            # Delete gesture
            r_del = client.delete(f"/api/studio/gestures/{gid}")
            self.assertEqual(r_del.status_code, 200)

    def test_model_training_validation_and_registry(self) -> None:
        import numpy as np
        from src.custom_gestures import GestureCategory, RecordedFrame, RecordedSample

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = AppConfig(
                studio=StudioConfig(
                    datasets_dir=str(root / "ds"),
                    models_dir=str(root / "models"),
                    db_path=str(root / "studio.db"),
                ),
                isl=ISLConfig(
                    datasets_dir=str(root / "isl_ds"),
                    models_dir=str(root / "isl_models"),
                    db_path=str(root / "isl.db"),
                ),
            )
            svc = CommandCenterService(cfg)
            client = _authed_client(svc)

            # Training with empty dataset should fail cleanly with 400
            r_fail = client.post(
                "/api/models/train",
                json={"model_name": "empty_test", "algorithm": "random_forest"},
            )
            self.assertEqual(r_fail.status_code, 400)
            self.assertEqual(client.get("/api/models/training-status").json()["status"], "failed")

            # Seed 2 static single-hand gestures across 4 sessions each
            g1 = svc.gesture_manager.create_gesture("alpha_pose", GestureCategory.STATIC_SINGLE_HAND)
            g2 = svc.gesture_manager.create_gesture("beta_pose", GestureCategory.STATIC_SINGLE_HAND)
            for idx in range(4):
                pts1 = tuple((0.1 + 0.01 * idx, 0.2, 0.0) for _ in range(21))
                pts2 = tuple((0.8 - 0.01 * idx, 0.7, 0.0) for _ in range(21))
                for g, pts in ((g1, pts1), (g2, pts2)):
                    frames = tuple(
                        RecordedFrame(
                            timestamp=float(t) * 0.05,
                            left_landmarks=pts,
                            right_landmarks=None,
                            hands_detected=1,
                            inter_hand_distance=None,
                        )
                        for t in range(3)
                    )
                    svc.dataset_collector.add_sample(
                        RecordedSample(
                            sample_id=f"smp_{g.name}_{idx}",
                            gesture_id=g.gesture_id,
                            gesture_name=g.name,
                            category=g.category.value,
                            handedness="left",
                            session_id=f"ses_{idx}",
                            frames=frames,
                            duration_sec=0.2,
                            is_valid=True,
                        )
                    )

            r_train = client.post(
                "/api/models/train",
                json={
                    "model_name": "custom_alpha_beta",
                    "algorithm": "random_forest",
                    "gesture_type": "static",
                    "hand_mode": "single_hand",
                    "n_estimators": 20,
                    "activate": True,
                },
            )
            self.assertEqual(r_train.status_code, 201)
            model_id = r_train.json()["model"]["model_id"]
            self.assertTrue(r_train.json()["model"]["is_active"])
            self.assertIn("confusion_matrix", r_train.json()["evaluation"]["train_metrics"])

            r_deact = client.post(f"/api/models/{model_id}/deactivate")
            self.assertEqual(r_deact.status_code, 200)
            self.assertFalse(r_deact.json()["is_active"])

            r_act = client.post(f"/api/models/{model_id}/activate")
            self.assertEqual(r_act.status_code, 200)
            self.assertTrue(r_act.json()["is_active"])

            r_del = client.delete(f"/api/models/{model_id}")
            self.assertEqual(r_del.status_code, 200)

    def test_isl_gesture_os_analytics_profiles_and_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = AppConfig(
                studio=StudioConfig(
                    datasets_dir=str(root / "ds"),
                    models_dir=str(root / "models"),
                    db_path=str(root / "studio.db"),
                ),
                isl=ISLConfig(
                    datasets_dir=str(root / "isl_ds"),
                    models_dir=str(root / "isl_models"),
                    db_path=str(root / "isl.db"),
                ),
            )
            svc = CommandCenterService(cfg)
            client = _authed_client(svc)

            # ISL state & actions
            r_isl = client.get("/api/isl/state")
            self.assertEqual(r_isl.status_code, 200)
            self.assertGreater(len(r_isl.json()["vocabulary"]), 0)
            self.assertIn("C", r_isl.json()["supported_geometric_letters"])
            self.assertEqual(client.post("/api/isl/action", json={"action": "toggle_auto_speak"}).status_code, 200)
            self.assertEqual(client.post("/api/isl/action", json={"action": "clear"}).status_code, 200)

            # Gesture OS explicit enable, config, mapping toggle, disable, e-stop reset
            r_os = client.get("/api/gesture-os/state")
            self.assertEqual(r_os.json()["state"], "disabled")
            self.assertGreaterEqual(len(r_os.json()["mappings"]), 5)
            first_map_id = r_os.json()["mappings"][0]["mapping_id"]
            r_tog = client.post(f"/api/gesture-os/mappings/{first_map_id}/toggle")
            self.assertEqual(r_tog.status_code, 200)
            self.assertFalse(r_tog.json()["mappings"][0]["enabled"])
            self.assertEqual(client.post("/api/gesture-os/enable").json()["status_label"], "ACTIVE")
            r_cfg = client.post("/api/gesture-os/config", json={"mouse_sensitivity": 1.8})
            self.assertEqual(r_cfg.json()["mouse_sensitivity"], 1.8)
            self.assertEqual(client.post("/api/gesture-os/disable").json()["state"], "disabled")
            client.post("/api/emergency-stop")
            self.assertEqual(client.post("/api/gesture-os/reset-estop").json()["state"], "disabled")

            # Analytics
            svc.record_telemetry(fps=30.0, latency_ms=11.0, hands_detected=1, current_gesture="peace_sign")
            r_ana = client.get("/api/analytics")
            self.assertEqual(r_ana.status_code, 200)
            self.assertEqual(r_ana.json()["total_recognitions"], 1)
            self.assertEqual(r_ana.json()["gesture_counts"]["peace_sign"], 1)

            # Profiles
            r_prof = client.post("/api/profiles", json={"name": "Lab Demo", "cursor_sensitivity": 1.6})
            self.assertEqual(r_prof.status_code, 201)
            pid = r_prof.json()["profile_id"]
            self.assertEqual(client.post(f"/api/profiles/{pid}/activate").status_code, 200)
            self.assertEqual(client.delete(f"/api/profiles/{pid}").status_code, 200)

            # Settings
            r_set = client.put("/api/settings", json={"camera": {"width": 1280, "height": 720, "fps": 60}})
            self.assertEqual(r_set.status_code, 200)
            self.assertEqual(r_set.json()["camera"]["width"], 1280)
            r_reset = client.post("/api/settings/reset")
            self.assertEqual(r_reset.status_code, 200)


if __name__ == "__main__":
    unittest.main()
