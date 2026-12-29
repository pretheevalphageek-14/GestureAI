"""Configurable city camera feed loader and validator for Holo Desk."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

DEFAULT_CAMERAS_PATH = Path("config/cameras.json")


@dataclass
class CameraFeedConfig:
    """Validated camera stream configuration for a city."""

    city: str
    display_name: str
    stream_url: str = ""
    provider: str = "youtube"
    embed_url: str = ""
    enabled: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


def is_safe_http_url(url: str) -> bool:
    """Allow empty string (unconfigured) or valid http/https URLs only."""
    clean = (url or "").strip()
    if not clean:
        return True
    parsed = urlparse(clean)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def load_cameras_config(path: Path = DEFAULT_CAMERAS_PATH) -> List[CameraFeedConfig]:
    """Load and validate city camera configurations from JSON."""
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw.get("cameras", [])
    result: List[CameraFeedConfig] = []
    for entry in items:
        stream_url = str(entry.get("stream_url", "")).strip()
        embed_url = str(entry.get("embed_url", "")).strip()
        if not is_safe_http_url(stream_url) or not is_safe_http_url(embed_url):
            raise ValueError(f"Invalid stream URL for city '{entry.get('city', 'unknown')}'.")
        result.append(
            CameraFeedConfig(
                city=str(entry.get("city", "")).strip().lower(),
                display_name=str(entry.get("display_name", "")).strip(),
                stream_url=stream_url,
                provider=str(entry.get("provider", "youtube")).strip().lower(),
                embed_url=embed_url,
                enabled=bool(entry.get("enabled", True)),
                metadata=dict(entry.get("metadata", {})),
            )
        )
    return result


def save_cameras_config(
    cameras: List[CameraFeedConfig], path: Path = DEFAULT_CAMERAS_PATH
) -> List[Dict[str, Any]]:
    for cam in cameras:
        if not is_safe_http_url(cam.stream_url) or not is_safe_http_url(cam.embed_url):
            raise ValueError(f"Invalid stream URL for city '{cam.city}'.")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"cameras": [asdict(c) for c in cameras]}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload["cameras"]
