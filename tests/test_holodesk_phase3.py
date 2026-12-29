"""Phase 3 tests for Holo Desk double-clap wake-up system."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from src.api.server import create_app
from src.dashboard.app_state import CommandCenterService
from src.voice.clap_detector import ClapDetector, ClapDetectorConfig


class TestHoloDeskPhase3(unittest.TestCase):
    def _clap_chunk(self, amplitude: float = 0.8) -> np.ndarray:
        arr = np.zeros(1024, dtype=np.float32)
        arr[100:160] = amplitude
        return arr

    def _noise_chunk(self, amplitude: float = 0.015) -> np.ndarray:
        return np.full(1024, amplitude, dtype=np.float32)

    def test_double_clap_detection_timing_and_cooldown(self) -> None:
        wakes = []
        det = ClapDetector(
            config=ClapDetectorConfig(
                peak_threshold=0.35,
                min_clap_gap_sec=0.14,
                max_double_clap_window_sec=0.85,
                cooldown_sec=3.0,
            ),
            on_double_clap=lambda: wakes.append(True),
        )
        # Disabled by default (privacy)
        self.assertFalse(det.is_enabled)
        self.assertFalse(det.process_audio_chunk(self._clap_chunk(), timestamp=1.0))

        # Enable directly for signal-processing unit test
        det._enabled = True
        # Background noise rejected
        self.assertFalse(det.process_audio_chunk(self._noise_chunk(), timestamp=1.1))
        # First clap
        self.assertFalse(det.process_audio_chunk(self._clap_chunk(), timestamp=2.0))
        # Second clap within window -> wake
        self.assertTrue(det.process_audio_chunk(self._clap_chunk(), timestamp=2.35))
        self.assertEqual(det.wake_count, 1)

        # Cooldown blocks immediate re-trigger
        self.assertFalse(det.process_audio_chunk(self._clap_chunk(), timestamp=3.0))
        self.assertFalse(det.process_audio_chunk(self._clap_chunk(), timestamp=3.3))

        # Single clap expires outside window
        self.assertFalse(det.process_audio_chunk(self._clap_chunk(), timestamp=7.0))
        self.assertFalse(det.process_audio_chunk(self._clap_chunk(), timestamp=8.5))

    def test_microphone_failure_handled_safely(self) -> None:
        det = ClapDetector()
        with patch.dict("sys.modules", {"sounddevice": None}):
            st = det.enable()
        self.assertFalse(st["enabled"])
        self.assertEqual(st["mic_status"], "ERROR")
        self.assertIsNotNone(st["last_error"])

    def test_wake_sequence_and_api(self) -> None:
        svc = CommandCenterService()
        app = create_app(svc)
        token = app.state.auth.token
        client = TestClient(app, headers={"Authorization": f"Bearer {token}"})

        st0 = client.get("/api/holodesk/state").json()
        self.assertEqual(st0["holo_state"], "asleep")
        self.assertFalse(st0["mic"]["enabled"])

        woke = client.post("/api/holodesk/wake").json()
        self.assertIn(woke["holo_state"], ("booting", "awake"))

        slept = client.post("/api/holodesk/sleep").json()
        self.assertEqual(slept["holo_state"], "asleep")
