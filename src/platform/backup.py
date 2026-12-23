"""Verified backup and restore for GestureAI databases, models, datasets, and profiles."""

from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from src.platform.security import SecurityValidationError, safe_extract_zip, sha256_file


class BackupError(Exception):
    """Raised when backup creation, validation, or restore fails."""


def create_backup_archive(
    output_zip_path: Path | str,
    data_root: Path | str,
    app_version: str,
) -> Dict[str, Any]:
    """Create a checksummed backup zip of databases, profiles, models, and datasets."""
    root = Path(data_root).resolve()
    out = Path(output_zip_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    candidates: List[Path] = []
    for sub in ("datasets", "models"):
        folder = root / sub
        if folder.exists():
            for f in sorted(folder.rglob("*")):
                if f.is_file() and not f.name.endswith(("-wal", "-shm")):
                    candidates.append(f)

    manifest_files: Dict[str, str] = {}
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in candidates:
            rel = file_path.relative_to(root).as_posix()
            manifest_files[rel] = sha256_file(file_path)
            zf.write(file_path, arcname=rel)

        manifest = {
            "app_version": app_version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "file_count": len(manifest_files),
            "files": manifest_files,
        }
        zf.writestr("backup_manifest.json", json.dumps(manifest, indent=2))

    return {
        "backup_path": str(out),
        "file_count": len(manifest_files),
        "size_bytes": out.stat().st_size,
        "created_at": manifest["created_at"],
    }


def validate_backup_archive(zip_path: Path | str) -> Dict[str, Any]:
    """Validate archive structure and per-file SHA-256 checksums in an isolated temp dir."""
    zpath = Path(zip_path)
    if not zpath.exists():
        raise BackupError(f"Backup file not found: {zpath}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        try:
            safe_extract_zip(zpath, tmp_dir)
        except SecurityValidationError as exc:
            raise BackupError(str(exc)) from exc

        manifest_path = tmp_dir / "backup_manifest.json"
        if not manifest_path.exists():
            raise BackupError("Missing backup_manifest.json in archive.")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files: Dict[str, str] = manifest.get("files", {})
        corrupted: List[str] = []
        for rel, expected_sha in files.items():
            extracted_file = tmp_dir / rel
            if not extracted_file.exists():
                corrupted.append(rel)
            elif sha256_file(extracted_file).lower() != expected_sha.lower():
                corrupted.append(rel)

        if corrupted:
            raise BackupError(f"Corrupted or missing backup entries: {corrupted}")

        return {
            "valid": True,
            "app_version": manifest.get("app_version"),
            "created_at": manifest.get("created_at"),
            "file_count": len(files),
        }


def restore_backup_archive(
    zip_path: Path | str,
    target_data_root: Path | str,
    *,
    confirm_overwrite: bool = False,
) -> Dict[str, Any]:
    """Restore a validated backup archive; requires confirm_overwrite if target has data."""
    info = validate_backup_archive(zip_path)
    target = Path(target_data_root).resolve()
    has_existing = (target / "datasets").exists() and any((target / "datasets").rglob("*"))
    if has_existing and not confirm_overwrite:
        raise BackupError(
            "Target directory already contains user data. Set confirm_overwrite=True to proceed."
        )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        safe_extract_zip(Path(zip_path), tmp_dir)
        manifest = json.loads((tmp_dir / "backup_manifest.json").read_text(encoding="utf-8"))
        restored_count = 0
        for rel in manifest.get("files", {}):
            src = tmp_dir / rel
            dst = target / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            restored_count += 1

    return {
        "restored": True,
        "restored_files": restored_count,
        "backup_version": info.get("app_version"),
    }
