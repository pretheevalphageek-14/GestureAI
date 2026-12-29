"""Offline Vosk voice assistant with strict awake-state gating, cooldowns, and TTS."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Optional

from src.isl.tts_engine import ISLTTSController
from src.voice.command_parser import (
    VoiceActionType,
    VoiceCommandIntent,
    parse_voice_command,
)

logger = logging.getLogger(__name__)


@dataclass
class VoskAssistantConfig:
    """Configuration for offline Vosk speech recognition."""

    model_path: Path = Path("models/vosk-model-small-en-us-0.15")
    sample_rate: int = 16000
    command_cooldown_sec: float = 1.5
    duplicate_window_sec: float = 2.5


class VoskVoiceAssistant:
    """Separates Vosk speech recognition, command parsing, and safe UI execution."""

    def __init__(
        self,
        tts: Optional[ISLTTSController] = None,
        is_awake_fn: Optional[Callable[[], bool]] = None,
        on_execute_intent: Optional[Callable[[VoiceCommandIntent], None]] = None,
        config: Optional[VoskAssistantConfig] = None,
    ) -> None:
        self.config = config or VoskAssistantConfig()
        self._tts = tts
        self._is_awake_fn = is_awake_fn or (lambda: True)
        self._on_execute_intent = on_execute_intent

        self._lock = threading.Lock()
        self._model: Any = None
        self._recognizer: Any = None
        self._stream: Any = None
        self._enabled: bool = False
        self.model_loaded: bool = False
        self.mic_status: str = "DISABLED"
        self.last_error: Optional[str] = None
        self.last_transcript: str = ""
        self.last_response: str = ""
        self._last_cmd_ts: float = -10.0
        self._last_cmd_key: Optional[str] = None
        self.pending_ui_actions: Deque[Dict[str, Any]] = deque(maxlen=20)

    def load_model(self, model_path: Optional[Path] = None) -> bool:
        """Load offline Vosk model if present on disk."""
        target = Path(model_path or self.config.model_path)
        if not target.exists():
            self.model_loaded = False
            self.last_error = f"Vosk model directory not found at '{target}'."
            return False
        try:
            from vosk import KaldiRecognizer, Model

            self._model = Model(str(target))
            self._recognizer = KaldiRecognizer(self._model, self.config.sample_rate)
            self.model_loaded = True
            self.last_error = None
            return True
        except Exception as exc:
            self.model_loaded = False
            self.last_error = str(exc)
            logger.warning("Failed to load Vosk model: %s", exc)
            return False

    def enable(self) -> Dict[str, Any]:
        """Enable offline microphone recognition (loads model if available)."""
        with self._lock:
            if not self.model_loaded:
                self.load_model()
            if not self.model_loaded:
                self._enabled = False
                self.mic_status = "MODEL_MISSING"
                return self.get_state()
            try:
                import sounddevice as sd

                self._enabled = True
                self._stream = sd.RawInputStream(
                    samplerate=self.config.sample_rate,
                    blocksize=4000,
                    dtype="int16",
                    channels=1,
                    callback=self._audio_callback,
                )
                self._stream.start()
                self.mic_status = "LISTENING"
                self.last_error = None
            except Exception as exc:
                self._enabled = False
                self._stream = None
                self.mic_status = "ERROR"
                self.last_error = str(exc)
        return self.get_state()

    def disable(self) -> Dict[str, Any]:
        with self._lock:
            self._enabled = False
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:
                    pass
                self._stream = None
            self.mic_status = "DISABLED"
        return self.get_state()

    def _audio_callback(self, indata: bytes, frames: int, time_info: Any, status: Any) -> None:
        if not self._enabled or self._recognizer is None:
            return
        try:
            if self._recognizer.AcceptWaveform(bytes(indata)):
                result = json.loads(self._recognizer.Result() or "{}")
                text = str(result.get("text", "")).strip()
                if text:
                    self.process_transcript(text, timestamp=time.monotonic())
        except Exception as exc:
            logger.debug("Vosk recognizer error: %s", exc)

    def process_transcript(
        self, transcript: str, timestamp: Optional[float] = None
    ) -> Dict[str, Any]:
        """Validate, deduplicate, and execute a recognized transcript when awake."""
        ts = time.monotonic() if timestamp is None else timestamp
        self.last_transcript = transcript

        if not self._is_awake_fn():
            return {
                "executed": False,
                "reason": "holodesk_asleep",
                "intent": None,
            }

        intent = parse_voice_command(transcript)
        if intent.action == VoiceActionType.UNKNOWN:
            self.last_response = intent.spoken_response
            return {
                "executed": False,
                "reason": "unknown_command",
                "intent": intent.action.value,
                "spoken_response": intent.spoken_response,
            }

        cmd_key = f"{intent.action.value}:{intent.target}"
        if (ts - self._last_cmd_ts) < self.config.command_cooldown_sec:
            return {
                "executed": False,
                "reason": "cooldown",
                "intent": intent.action.value,
            }
        if (
            self._last_cmd_key == cmd_key
            and (ts - self._last_cmd_ts) < self.config.duplicate_window_sec
        ):
            return {
                "executed": False,
                "reason": "duplicate_suppressed",
                "intent": intent.action.value,
            }

        self._last_cmd_ts = ts
        self._last_cmd_key = cmd_key
        self.last_response = intent.spoken_response

        self.pending_ui_actions.append(
            {
                "action": intent.action.value,
                "target": intent.target,
                "timestamp": ts,
            }
        )
        if self._on_execute_intent is not None:
            self._on_execute_intent(intent)
        if self._tts is not None and intent.spoken_response:
            try:
                self._tts.speak(intent.spoken_response, is_confirmed=True)
            except Exception:
                pass

        return {
            "executed": True,
            "reason": "ok",
            "intent": intent.action.value,
            "target": intent.target,
            "spoken_response": intent.spoken_response,
        }

    def drain_ui_actions(self) -> list[Dict[str, Any]]:
        actions = list(self.pending_ui_actions)
        self.pending_ui_actions.clear()
        return actions

    def get_state(self) -> Dict[str, Any]:
        return {
            "enabled": self._enabled,
            "model_loaded": self.model_loaded,
            "model_path": str(self.config.model_path),
            "mic_status": self.mic_status,
            "last_error": self.last_error,
            "last_transcript": self.last_transcript,
            "last_response": self.last_response,
        }
