"""SQLite integrity checks, WAL hardening, and schema migration tracking."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

CURRENT_SCHEMA_VERSION = 1


def ensure_db_health(db_path: Path | str) -> Dict[str, Any]:
    """Enable WAL mode, verify SQLite integrity, and record schema version."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        integrity_row = conn.execute("PRAGMA integrity_check;").fetchone()
        integrity_ok = bool(integrity_row and str(integrity_row[0]).lower() == "ok")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                description TEXT NOT NULL,
                applied_at TEXT NOT NULL
            )
            """
        )
        existing = conn.execute(
            "SELECT MAX(version) FROM schema_migrations"
        ).fetchone()
        cur_ver = int(existing[0]) if (existing and existing[0] is not None) else 0
        if cur_ver < CURRENT_SCHEMA_VERSION:
            conn.execute(
                """
                INSERT OR REPLACE INTO schema_migrations (version, description, applied_at)
                VALUES (?, ?, ?)
                """,
                (
                    CURRENT_SCHEMA_VERSION,
                    "Phase 8 WAL + integrity + migration baseline",
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            cur_ver = CURRENT_SCHEMA_VERSION
        conn.commit()
        return {
            "db_path": str(path),
            "integrity": "ok" if integrity_ok else str(integrity_row),
            "healthy": integrity_ok,
            "schema_version": cur_ver,
            "exists": path.exists(),
        }
    finally:
        conn.close()
