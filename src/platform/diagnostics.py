"""Structured rotating file logging and sanitized diagnostic bundle export."""

from __future__ import annotations

import json
import logging
import zipfile
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict

from src.platform.compatibility import probe_system_capabilities
from src.platform.database import ensure_db_health
from src.platform.security import sanitize_log_text

if TYPE_CHECKING:
    from src.dashboard.app_state import CommandCenterService


def configure_production_logging(
    log_dir: Path | str,
    level: int = logging.INFO,
) -> Path:
    """Attach a rotating file handler for GestureAI diagnostics."""
    dir_path = Path(log_dir)
    dir_path.mkdir(parents=True, exist_ok=True)
    log_file = dir_path / "gestureai.log"

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Avoid duplicate rotating handlers on the same file
    for handler in root_logger.handlers:
        if isinstance(handler, RotatingFileHandler) and Path(handler.baseFilename) == log_file.resolve():
            return log_file

    fh = RotatingFileHandler(
        log_file,
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    fh.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    )
    root_logger.addHandler(fh)
    return log_file


def export_diagnostic_bundle(
    output_zip_path: Path | str,
    service: "CommandCenterService",
    log_file: Path | None = None,
) -> Dict[str, Any]:
    """Export sanitized diagnostics (no webcam frames or raw private recordings)."""
    out = Path(output_zip_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "capabilities": probe_system_capabilities(probe_cameras=False),
        "status": service.get_status(),
        "settings": service.get_settings(),
        "database_health": {
            "studio": ensure_db_health(service.config.studio.db_path),
            "isl": ensure_db_health(service.config.isl.db_path),
        },
        "notifications": service.list_notifications()[:30],
    }
    sanitized_summary = sanitize_log_text(json.dumps(summary, indent=2))

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("diagnostics.json", sanitized_summary)
        if log_file and log_file.exists():
            tail = log_file.read_text(encoding="utf-8", errors="replace")[-65536:]
            zf.writestr("gestureai_tail.log", sanitize_log_text(tail))

    return {
        "diagnostic_path": str(out),
        "size_bytes": out.stat().st_size,
        "exported_at": summary["exported_at"],
    }
