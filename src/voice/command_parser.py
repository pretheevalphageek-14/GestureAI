"""Strict allowlisted offline voice command parser for Holo Desk."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class VoiceActionType(str, Enum):
    """Allowlisted Holo Desk voice command actions (never executes shell commands)."""

    OPEN_CAMERA = "open_camera"
    SHOW_GLOBE = "show_globe"
    CLOSE_ALL = "close_all"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class VoiceCommandIntent:
    """Parsed intent from a recognized speech transcript."""

    action: VoiceActionType
    target: Optional[str] = None
    raw_transcript: str = ""
    spoken_response: str = ""


SUPPORTED_CITIES = ("istanbul", "helsinki", "tokyo")


def parse_voice_command(transcript: str) -> VoiceCommandIntent:
    """Parse normalized offline speech transcript into a validated intent."""
    clean = re.sub(r"[^a-z0-9\s]", " ", (transcript or "").lower())
    clean = " ".join(clean.split())
    if not clean:
        return VoiceCommandIntent(
            action=VoiceActionType.UNKNOWN,
            raw_transcript=transcript,
            spoken_response="",
        )

    for city in SUPPORTED_CITIES:
        if f"open cameras in {city}" in clean or f"open camera in {city}" in clean:
            return VoiceCommandIntent(
                action=VoiceActionType.OPEN_CAMERA,
                target=city,
                raw_transcript=clean,
                spoken_response=f"Opening live cameras in {city.title()}.",
            )

    if "show globe" in clean or "open globe" in clean:
        return VoiceCommandIntent(
            action=VoiceActionType.SHOW_GLOBE,
            target="globe",
            raw_transcript=clean,
            spoken_response="Displaying interactive 3D globe.",
        )

    if "close all" in clean:
        return VoiceCommandIntent(
            action=VoiceActionType.CLOSE_ALL,
            target="all",
            raw_transcript=clean,
            spoken_response="Closing all holographic windows.",
        )

    return VoiceCommandIntent(
        action=VoiceActionType.UNKNOWN,
        raw_transcript=clean,
        spoken_response="Command not recognized.",
    )
