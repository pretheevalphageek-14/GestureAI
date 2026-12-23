"""Security helpers for path containment, safe archive extraction, and checksums."""

from __future__ import annotations

import hashlib
import hmac
import re
import zipfile
from pathlib import Path
from typing import List


class SecurityValidationError(Exception):
    """Raised when a file, archive, or path fails security validation."""


def ensure_within_directory(target: Path, base_dir: Path) -> Path:
    """Resolve target and verify it resides inside base_dir (prevents path traversal)."""
    resolved_base = base_dir.resolve()
    resolved_target = target.resolve()
    if resolved_target != resolved_base and resolved_base not in resolved_target.parents:
        raise SecurityValidationError(
            f"Path '{resolved_target}' escapes allowed directory '{resolved_base}'."
        )
    return resolved_target


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected_hex: str) -> bool:
    """Constant-time SHA-256 verification."""
    actual = sha256_file(path)
    return hmac.compare_digest(actual.lower(), expected_hex.strip().lower())


def safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    *,
    max_files: int = 2000,
    max_uncompressed_bytes: int = 512 * 1024 * 1024,
) -> List[Path]:
    """Extract a zip archive safely with ZipSlip, symlink, and zip-bomb guards."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: List[Path] = []
    total_size = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > max_files:
            raise SecurityValidationError(
                f"Archive contains too many entries ({len(infos)} > {max_files})."
            )
        for info in infos:
            if info.is_dir():
                continue
            # Reject Windows/POSIX absolute paths and traversal segments
            raw_name = info.filename.replace("\\", "/")
            if raw_name.startswith("/") or ":" in raw_name.split("/")[0]:
                raise SecurityValidationError(f"Unsafe archive entry path: {info.filename}")
            # Reject symlinks (Unix external_attr S_IFLNK = 0o120000)
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise SecurityValidationError(f"Symlink entry blocked: {info.filename}")

            total_size += info.file_size
            if total_size > max_uncompressed_bytes:
                raise SecurityValidationError("Archive exceeds maximum uncompressed size limit.")

            target = ensure_within_directory(dest_dir / raw_name, dest_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                dst.write(src.read())
            extracted.append(target)

    return extracted


_USER_PATH_RE = re.compile(r"([A-Za-z]:\\Users\\)([^\\/\s]+)", re.IGNORECASE)


def sanitize_log_text(text: str) -> str:
    """Redact local Windows username segments from diagnostic logs."""
    return _USER_PATH_RE.sub(r"\1<REDACTED>", text)
