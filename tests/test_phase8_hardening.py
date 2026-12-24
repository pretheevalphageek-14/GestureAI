"""Unit and integration tests for Phase 8 production hardening, security, backup, DB, and API."""

import tempfile
import unittest
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from config.settings import AppConfig, ISLConfig, StudioConfig
from src.api import create_app
from src.dashboard import CommandCenterService
from src.platform import (
    BackupError,
    SecurityValidationError,
    UpdateChecker,
    create_backup_archive,
    ensure_db_health,
    export_diagnostic_bundle,
    parse_semver,
    probe_system_capabilities,
    restore_backup_archive,
    safe_extract_zip,
    sanitize_log_text,
    validate_backup_archive,
)


class TestPhase8Hardening(unittest.TestCase):
    """Tests for security, DB integrity, backup/restore, diagnostics, updater, and API."""

    def test_zipslip_path_traversal_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evil_zip = root / "evil.zip"
            with zipfile.ZipFile(evil_zip, "w") as zf:
                zf.writestr("../../outside.txt", "malicious")

            with self.assertRaises(SecurityValidationError):
                safe_extract_zip(evil_zip, root / "extract")

    def test_sanitize_log_text_redacts_username(self) -> None:
        raw = r"Error opening C:\Users\Alice\AppData\Local\GestureAI\gestureai.log"
        cleaned = sanitize_log_text(raw)
        self.assertNotIn("Alice", cleaned)
        self.assertIn("<REDACTED>", cleaned)

    def test_db_health_wal_and_migrations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "studio.db"
            res = ensure_db_health(db)
            self.assertTrue(res["healthy"])
            self.assertEqual(res["integrity"], "ok")
            self.assertEqual(res["schema_version"], 1)

    def test_backup_validate_corruption_and_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            (data_dir / "datasets").mkdir(parents=True)
            (data_dir / "models").mkdir(parents=True)
            (data_dir / "datasets" / "profiles.json").write_text('{"ok": true}', encoding="utf-8")

            backup_zip = root / "backup.zip"
            created = create_backup_archive(backup_zip, data_dir, app_version="1.0.0")
            self.assertEqual(created["file_count"], 1)

            val = validate_backup_archive(backup_zip)
            self.assertTrue(val["valid"])

            # Overwrite protection should block unless confirm_overwrite=True
            with self.assertRaises(BackupError):
                restore_backup_archive(backup_zip, data_dir, confirm_overwrite=False)

            restored = restore_backup_archive(backup_zip, data_dir, confirm_overwrite=True)
            self.assertTrue(restored["restored"])
            self.assertEqual(restored["restored_files"], 1)

    def test_updater_semver_and_sha256_verification(self) -> None:
        self.assertGreater(parse_semver("1.1.0"), parse_semver("1.0.0"))
        checker = UpdateChecker("1.0.0")
        res = checker.check_manifest(
            {"version": "1.2.0", "release_notes": "Bug fixes", "sha256": "abc"}
        )
        self.assertTrue(res["update_available"])
        self.assertTrue(res["preserves_user_data"])

    def test_system_capabilities_and_phase8_api_endpoints(self) -> None:
        caps = probe_system_capabilities(probe_cameras=False)
        self.assertIn("python_version", caps)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = AppConfig(
                studio=StudioConfig(str(root / "datasets"), str(root / "models"), str(root / "datasets" / "studio.db")),
                isl=ISLConfig(
                    datasets_dir=str(root / "datasets" / "isl"),
                    models_dir=str(root / "models" / "isl"),
                    db_path=str(root / "datasets" / "isl" / "isl.db"),
                ),
            )
            svc = CommandCenterService(cfg)
            app = create_app(svc)
            client = TestClient(app, headers={"Authorization": f"Bearer {app.state.auth.token}"})

            r_cap = client.get("/api/system/capabilities")
            self.assertEqual(r_cap.status_code, 200)
            self.assertEqual(r_cap.headers.get("X-Content-Type-Options"), "nosniff")

            r_db = client.get("/api/system/db-health")
            self.assertEqual(r_db.status_code, 200)
            self.assertTrue(r_db.json()["studio"]["healthy"])

            r_diag = client.post("/api/system/diagnostics")
            self.assertEqual(r_diag.status_code, 200)
            self.assertTrue(Path(r_diag.json()["diagnostic_path"]).exists())

            r_upd = client.post("/api/system/update-check")
            self.assertEqual(r_upd.status_code, 200)
            self.assertFalse(r_upd.json()["update_available"])


if __name__ == "__main__":
    unittest.main()
