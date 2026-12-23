"""Centralized runtime path resolution for development and packaged builds."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RuntimePaths:
    """Resolved filesystem paths for source-tree and PyInstaller execution."""

    is_frozen: bool
    bundle_root: Path
    data_root: Path
    frontend_dist_dir: Path
    datasets_dir: Path
    models_dir: Path
    studio_db_path: Path
    isl_datasets_dir: Path
    isl_models_dir: Path
    isl_db_path: Path
    logs_dir: Path
    backups_dir: Path


def get_runtime_paths() -> RuntimePaths:
    """Resolve application asset and writable user-data directories safely."""
    is_frozen = bool(getattr(sys, "frozen", False))
    if is_frozen and hasattr(sys, "_MEIPASS"):
        bundle_root = Path(getattr(sys, "_MEIPASS")).resolve()
    else:
        bundle_root = Path(__file__).resolve().parents[2]

    env_data = os.environ.get("GESTUREAI_DATA_DIR", "").strip()
    if env_data:
        data_root = Path(env_data).resolve()
    elif is_frozen:
        local_app = os.environ.get("LOCALAPPDATA")
        base = Path(local_app) if local_app else Path.home() / "AppData" / "Local"
        data_root = (base / "GestureAI").resolve()
    else:
        data_root = bundle_root

    datasets_dir = data_root / "datasets"
    models_dir = data_root / "models"
    return RuntimePaths(
        is_frozen=is_frozen,
        bundle_root=bundle_root,
        data_root=data_root,
        frontend_dist_dir=bundle_root / "frontend" / "dist",
        datasets_dir=datasets_dir,
        models_dir=models_dir,
        studio_db_path=datasets_dir / "gestureai_studio.db",
        isl_datasets_dir=datasets_dir / "isl",
        isl_models_dir=models_dir / "isl",
        isl_db_path=datasets_dir / "isl" / "isl_studio.db",
        logs_dir=data_root / "logs",
        backups_dir=data_root / "backups",
    )
