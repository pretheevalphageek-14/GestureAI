"""Phase 5 tests for configurable city cameras and URL validation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.server import create_app
from src.dashboard.app_state import CommandCenterService
from src.platform.cameras import CameraFeedConfig, load_cameras_config, save_cameras_config


class TestHoloDeskPhase5(unittest.TestCase):
    def test_cameras_config_loads_and_rejects_unsafe_urls(self) -> None:
        cams = load_cameras_config(Path("config/cameras.json"))
        cities = [c.city for c in cams]
        self.assertEqual(cities, ["istanbul", "helsinki", "tokyo"])

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad_cameras.json"
            with self.assertRaises(ValueError):
                save_cameras_config(
                    [CameraFeedConfig(city="test", display_name="Test", embed_url="javascript:alert(1)")],
                    path=p,
                )

    def test_cameras_api_endpoint(self) -> None:
        app = create_app(CommandCenterService())
        token = app.state.auth.token
        client = TestClient(app, headers={"Authorization": f"Bearer {token}"})

        res = client.get("/api/holodesk/cameras")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(len(res.json()["cameras"]), 3)

        bad = client.put(
            "/api/holodesk/cameras",
            json={"cameras": [{"city": "x", "display_name": "X", "embed_url": "ftp://bad"}]},
        )
        self.assertEqual(bad.status_code, 400)
