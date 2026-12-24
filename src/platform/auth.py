"""Per-launch cryptographic token authentication, origin validation, and host validation."""

from __future__ import annotations

import hmac
import os
import secrets
from dataclasses import dataclass, field
from typing import Iterable, Optional, Set
from urllib.parse import urlparse


def _normalize_host(raw_host: str) -> str:
    """Extract lowercase hostname without port from a Host header."""
    host = raw_host.strip().lower()
    if host.startswith("["):
        end = host.find("]")
        return host[: end + 1] if end != -1 else host
    return host.split(":", 1)[0]


@dataclass
class SecurityConfig:
    """Explicitly configured trusted hosts and origins (never wildcard)."""

    trusted_hosts: Set[str] = field(
        default_factory=lambda: {"127.0.0.1", "localhost", "[::1]"}
    )
    trusted_origins: Set[str] = field(
        default_factory=lambda: {
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        }
    )
    allow_testserver: bool = True
    dev_mode: bool = field(
        default_factory=lambda: os.environ.get("GESTUREAI_DEV_MODE", "0") == "1"
    )


class LaunchAuthManager:
    """Manages a unique, non-logged, per-launch 256-bit bearer token."""

    def __init__(
        self,
        config: Optional[SecurityConfig] = None,
        token: Optional[str] = None,
    ) -> None:
        self.config = config or SecurityConfig()
        self._token: Optional[str] = token or secrets.token_urlsafe(32)
        self._active: bool = True

    @property
    def is_active(self) -> bool:
        return self._active and self._token is not None

    @property
    def token(self) -> str:
        if not self._active or self._token is None:
            raise RuntimeError("Launch token has been invalidated.")
        return self._token

    def invalidate(self) -> None:
        """Invalidate the launch token on server shutdown."""
        self._active = False
        self._token = None

    def verify_token(self, candidate: Optional[str]) -> bool:
        """Constant-time verification against the active per-launch token."""
        if not self._active or self._token is None or not candidate:
            return False
        return hmac.compare_digest(candidate.strip(), self._token)

    def extract_token_from_headers_and_query(
        self,
        authorization: Optional[str],
        x_token: Optional[str],
        query_token: Optional[str],
    ) -> Optional[str]:
        if authorization and authorization.lower().startswith("bearer "):
            return authorization[7:].strip()
        if x_token:
            return x_token.strip()
        if query_token:
            return query_token.strip()
        return None

    def is_valid_host(self, raw_host: Optional[str]) -> bool:
        """Validate Host header against explicit localhost/configured hosts."""
        if not raw_host:
            return False
        hostname = _normalize_host(raw_host)
        allowed = set(self.config.trusted_hosts)
        if self.config.allow_testserver:
            allowed.add("testserver")
        return hostname in allowed

    def is_valid_origin(
        self,
        origin: Optional[str],
        request_host: Optional[str] = None,
    ) -> bool:
        """Validate Origin header when present (never allows wildcard)."""
        if not origin:
            return True  # Non-browser or same-origin requests without Origin header
        clean = origin.strip().rstrip("/").lower()
        if clean == "null":
            return False
        if clean in {o.lower().rstrip("/") for o in self.config.trusted_origins}:
            return True
        parsed = urlparse(clean)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return False
        if request_host and parsed.netloc.lower() == request_host.strip().lower():
            return True
        return _normalize_host(parsed.netloc) in self.config.trusted_hosts and (
            parsed.hostname in ("127.0.0.1", "localhost")
        )
