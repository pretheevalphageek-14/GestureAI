"""Safe update-manifest verification and version comparison without silent overwrites."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from src.platform.security import verify_sha256

_SEMVER_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)")


def parse_semver(version_str: str) -> Tuple[int, int, int]:
    """Extract (major, minor, patch) tuple from version strings like '0.7.0-phase7'."""
    m = _SEMVER_RE.search(version_str)
    if not m:
        return (0, 0, 0)
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


@dataclass(frozen=True)
class UpdateManifest:
    """Verified update release metadata."""

    version: str
    release_notes: str
    package_url: str
    sha256: str


class UpdateChecker:
    """Evaluates update manifests and verifies downloaded installers before user confirmation."""

    def __init__(self, current_version: str) -> None:
        self.current_version = current_version

    def check_manifest(self, manifest_data: Dict[str, Any]) -> Dict[str, Any]:
        """Compare remote/local manifest version against current_version."""
        latest = str(manifest_data.get("version", "")).strip()
        if not latest:
            raise ValueError("Update manifest missing 'version'.")
        has_update = parse_semver(latest) > parse_semver(self.current_version)
        return {
            "current_version": self.current_version,
            "latest_version": latest,
            "update_available": has_update,
            "release_notes": str(manifest_data.get("release_notes", "")),
            "sha256": str(manifest_data.get("sha256", "")),
            "preserves_user_data": True,
        }

    @staticmethod
    def verify_package(package_path: Path | str, expected_sha256: str) -> bool:
        """Verify downloaded update binary matches manifest SHA-256 before installation."""
        path = Path(package_path)
        if not path.exists() or not expected_sha256.strip():
            return False
        return verify_sha256(path, expected_sha256)
