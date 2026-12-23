"""Offline-capable Text-to-Speech engine for confirmed ISL sentences."""

from __future__ import annotations

import base64
import logging
import subprocess
import sys
from dataclasses import dataclass
from typing import Optional, Protocol

logger = logging.getLogger(__name__)


class TTSBackend(Protocol):
    """Platform adapter for offline speech synthesis."""

    def speak(self, text: str, rate: int, voice: Optional[str]) -> bool:
        """Speak text asynchronously or synchronously. Returns True on start."""

    def stop(self) -> None:
        """Stop any currently playing speech."""


class WindowsSAPIBackend:
    """Offline Windows System.Speech SAPI backend (zero external dependencies)."""

    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen] = None

    def speak(self, text: str, rate: int, voice: Optional[str]) -> bool:
        if sys.platform != "win32":
            return False
        self.stop()

        # Map WPM-like rate (e.g. 100-250) to SAPI Rate (-10..10)
        sapi_rate = max(-10, min(10, int(round((rate - 175) / 15.0))))
        # Encode text as Base64 UTF-8 so no text ever enters PowerShell syntax
        b64_text = base64.b64encode(text.encode("utf-8")).decode("ascii")
        voice_cmd = ""
        if voice:
            b64_voice = base64.b64encode(voice.encode("utf-8")).decode("ascii")
            voice_cmd = (
                f"$v = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{b64_voice}')); "
                "try { $s.SelectVoice($v) } catch {}; "
            )

        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Rate = {sapi_rate}; "
            f"{voice_cmd}"
            f"$t = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{b64_text}')); "
            "$s.Speak($t)"
        )
        encoded = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
        try:
            self._proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-EncodedCommand", encoded],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                shell=False,
            )
            return True
        except Exception as exc:
            logger.warning("Windows SAPI TTS failed: %s", exc)
            return False

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception:
                pass
        self._proc = None


class NullTTSBackend:
    """Safe no-op fallback for unsupported or headless environments."""

    def speak(self, text: str, rate: int, voice: Optional[str]) -> bool:
        return False

    def stop(self) -> None:
        return None


def create_default_tts_backend() -> TTSBackend:
    if sys.platform == "win32":
        return WindowsSAPIBackend()
    return NullTTSBackend()


@dataclass(frozen=True)
class TTSConfig:
    """Configuration for offline Text-to-Speech output."""

    rate_wpm: int = 175
    voice: Optional[str] = None
    speak_only_confirmed: bool = True


class ISLTTSController:
    """Manages confirmed-text speech output, rate/voice settings, and stop controls."""

    def __init__(
        self,
        config: Optional[TTSConfig] = None,
        backend: Optional[TTSBackend] = None,
    ) -> None:
        self.config = config or TTSConfig()
        self.backend: TTSBackend = backend or create_default_tts_backend()
        self._last_spoken: Optional[str] = None

    def set_rate(self, rate_wpm: int) -> None:
        if not 60 <= rate_wpm <= 400:
            raise ValueError("rate_wpm must be between 60 and 400.")
        self.config = TTSConfig(
            rate_wpm=rate_wpm,
            voice=self.config.voice,
            speak_only_confirmed=self.config.speak_only_confirmed,
        )

    def set_voice(self, voice: Optional[str]) -> None:
        self.config = TTSConfig(
            rate_wpm=self.config.rate_wpm,
            voice=voice,
            speak_only_confirmed=self.config.speak_only_confirmed,
        )

    def speak(self, text: str, is_confirmed: bool = True) -> bool:
        """Speak text if non-empty and confirmed; prevents unstable intermediate chatter."""
        clean = text.strip()
        if not clean:
            return False
        if self.config.speak_only_confirmed and not is_confirmed:
            return False
        try:
            ok = self.backend.speak(clean, self.config.rate_wpm, self.config.voice)
            if ok:
                self._last_spoken = clean
            return ok
        except Exception as exc:
            logger.error("TTS playback error handled safely: %s", exc)
            return False

    def stop(self) -> None:
        """Stop active speech playback safely."""
        try:
            self.backend.stop()
        except Exception as exc:
            logger.error("TTS stop error handled safely: %s", exc)
