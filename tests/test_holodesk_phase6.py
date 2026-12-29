"""Phase 6 tests for Holo Desk system monitoring, GPU fallback, and voice alerts."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api.server import create_app
from src.dashboard.app_state import CommandCenterService
from src.isl.tts_engine import ISLTTSController, NullTTSBackend
from src.platform.system_monitor import SystemMonitor, SystemMonitorConfig


class TestHoloDeskPhase6(unittest.TestCase):
    def test_cpu_ram_and_graceful_gpu_fallback(self) -> None:
        with patch.dict("sys.modules", {"pynvml": None}):
            mon = SystemMonitor()
            sample = mon.sample(now=10.0, cpu_override=25.0, ram_override=40.0)
            self.assertEqual(sample["cpu_percent"], 25.0)
            self.assertEqual(sample["ram_percent"], 40.0)
            self.assertFalse(sample["gpu"]["available"])
            mon.shutdown()

    def test_hysteresis_cooldown_and_transition_alerts(self) -> None:
        spoken = []
        tts = ISLTTSController(backend=NullTTSBackend())
        tts.speak = lambda text, is_confirmed=True: (spoken.append(text) or True)

        mon = SystemMonitor(
            tts=tts,
            config=SystemMonitorConfig(
                high_threshold_pct=85.0,
                recovery_threshold_pct=70.0,
                alert_cooldown_sec=45.0,
            ),
        )
        # Normal load -> no alert
        mon.sample(now=0.0, cpu_override=30.0, ram_override=40.0)
        self.assertEqual(len(spoken), 0)

        # High load -> 1 warning
        mon.sample(now=50.0, cpu_override=90.0, ram_override=50.0)
        self.assertEqual(len(spoken), 1)
        self.assertIn("Warning", spoken[0])

        # Stays high -> no spam
        mon.sample(now=120.0, cpu_override=92.0, ram_override=50.0)
        self.assertEqual(len(spoken), 1)

        # Drops to 75% (above recovery 70% hysteresis) -> stays active
        mon.sample(now=180.0, cpu_override=75.0, ram_override=50.0)
        self.assertEqual(len(spoken), 1)

        # Drops below 70% -> 1 recovery notification
        mon.sample(now=240.0, cpu_override=55.0, ram_override=50.0)
        self.assertEqual(len(spoken), 2)
        self.assertIn("normal", spoken[1])
        mon.shutdown()

    def test_system_monitor_api_endpoint(self) -> None:
        app = create_app(CommandCenterService())
        token = app.state.auth.token
        client = TestClient(app, headers={"Authorization": f"Bearer {token}"})

        res = client.get("/api/holodesk/system-monitor")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertIn("cpu_percent", body)
        self.assertIn("ram_percent", body)
        self.assertIn("gpu", body)
        self.assertIn("camera_status", body)
