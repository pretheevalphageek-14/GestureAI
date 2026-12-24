"""Phase 8 production hardening, security, diagnostics, backup, and packaging helpers."""

from src.platform.auth import LaunchAuthManager, SecurityConfig
from src.platform.backup import (
    BackupError,
    create_backup_archive,
    restore_backup_archive,
    validate_backup_archive,
)
from src.platform.compatibility import probe_system_capabilities
from src.platform.database import CURRENT_SCHEMA_VERSION, ensure_db_health
from src.platform.diagnostics import (
    configure_production_logging,
    export_diagnostic_bundle,
)
from src.platform.paths import RuntimePaths, get_runtime_paths
from src.platform.security import (
    SecurityValidationError,
    ensure_within_directory,
    safe_extract_zip,
    sanitize_log_text,
    sha256_file,
    verify_sha256,
)
from src.platform.updater import UpdateChecker, UpdateManifest, parse_semver

__all__ = [
    "BackupError",
    "CURRENT_SCHEMA_VERSION",
    "LaunchAuthManager",
    "RuntimePaths",
    "SecurityConfig",
    "SecurityValidationError",
    "UpdateChecker",
    "UpdateManifest",
    "configure_production_logging",
    "create_backup_archive",
    "ensure_db_health",
    "ensure_within_directory",
    "export_diagnostic_bundle",
    "get_runtime_paths",
    "parse_semver",
    "probe_system_capabilities",
    "restore_backup_archive",
    "safe_extract_zip",
    "sanitize_log_text",
    "sha256_file",
    "validate_backup_archive",
    "verify_sha256",
]
