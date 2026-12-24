"""Phase 0 security tests: per-launch token, origin/host validation, WebSocket auth, and lifecycle."""

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from config.settings import AppConfig, ISLConfig, StudioConfig
from src.api import create_app
from src.dashboard import CommandCenterService
from src.platform import LaunchAuthManager, SecurityConfig


class TestPhase0Security(unittest.TestCase):
    """Verify API and WebSocket authentication, Origin/Host checks, and token lifecycle."""

    def _make_service(self, root: Path) -> CommandCenterService:
        cfg = AppConfig(
            studio=StudioConfig(str(root / "ds"), str(root / "models"), str(root / "studio.db")),
            isl=ISLConfig(
                datasets_dir=str(root / "isl_ds"),
                models_dir=str(root / "isl_models"),
                db_path=str(root / "isl.db"),
            ),
        )
        return CommandCenterService(cfg)

    def test_missing_invalid_and_valid_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = self._make_service(Path(tmp))
            app = create_app(svc)
            client = TestClient(app)

            # Missing token -> 401
            self.assertEqual(client.get("/api/status").status_code, 401)
            self.assertEqual(client.get("/api/health").status_code, 401)

            # Invalid token -> 401
            r_bad = client.get("/api/status", headers={"Authorization": "Bearer wrong-token"})
            self.assertEqual(r_bad.status_code, 401)

            # Valid token (Bearer & X-GestureAI-Token) -> 200
            token = app.state.auth.token
            self.assertEqual(
                client.get("/api/status", headers={"Authorization": f"Bearer {token}"}).status_code,
                200,
            )
            self.assertEqual(
                client.get("/api/status", headers={"X-GestureAI-Token": token}).status_code,
                200,
            )

    def test_invalid_origin_and_invalid_host_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = self._make_service(Path(tmp))
            app = create_app(svc)
            token = app.state.auth.token
            client = TestClient(app)

            # Untrusted Origin -> 403
            r_orig = client.get(
                "/api/status",
                headers={"Authorization": f"Bearer {token}", "Origin": "https://evil.example"},
            )
            self.assertEqual(r_orig.status_code, 403)

            # Invalid Host -> 403
            r_host = client.get(
                "/api/status",
                headers={"Authorization": f"Bearer {token}", "Host": "attacker.local:8000"},
            )
            self.assertEqual(r_host.status_code, 403)

            # Vite dev origin allowed with valid token, no wildcard CORS
            r_vite = client.get(
                "/api/status",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Origin": "http://localhost:5173",
                },
            )
            self.assertEqual(r_vite.status_code, 200)
            self.assertEqual(r_vite.headers.get("access-control-allow-origin"), "http://localhost:5173")

    def test_websocket_authentication_and_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = self._make_service(Path(tmp))
            app = create_app(svc)
            token = app.state.auth.token
            client = TestClient(app)

            # Unauthorized WebSocket -> rejected (close code 1008)
            with self.assertRaises(Exception):
                with client.websocket_connect("/ws/telemetry"):
                    pass

            with self.assertRaises(Exception):
                with client.websocket_connect("/ws/telemetry?token=bad"):
                    pass

            # Authorized WebSocket -> succeeds and returns status JSON
            with client.websocket_connect(f"/ws/telemetry?token={token}") as ws:
                data = ws.receive_json()
                self.assertIn("camera_status", data)

    def test_token_uniqueness_and_invalidation_on_shutdown(self) -> None:
        a1 = LaunchAuthManager(SecurityConfig())
        a2 = LaunchAuthManager(SecurityConfig())
        self.assertNotEqual(a1.token, a2.token)

        with tempfile.TemporaryDirectory() as tmp:
            svc = self._make_service(Path(tmp))
            app = create_app(svc, auth_manager=a1)
            token = a1.token
            with TestClient(app) as client:
                self.assertEqual(
                    client.get("/api/health", headers={"X-GestureAI-Token": token}).status_code,
                    200,
                )
            # After context exit (FastAPI shutdown lifespan), token must be invalidated
            self.assertFalse(a1.is_active)
            client2 = TestClient(app)
            self.assertEqual(
                client2.get("/api/health", headers={"X-GestureAI-Token": token}).status_code,
                401,
            )


if __name__ == "__main__":
    unittest.main()
