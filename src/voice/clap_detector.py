"""Double-clap wake-up detector using sounddevice with noise filtering and privacy controls."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ClapDetectorConfig:
    """Configurable sensitivity, timing window, and cooldown for double-clap detection."""

    sample_rate: int = 16000
    block_size: int = 1024
    peak_threshold: float = 0.35
    rms_spike_ratio: float = 3.2
    min_rms_threshold: float = 0.04
    noise_floor_alpha: float = 0.08
    min_clap_gap_sec: float = 0.14
    max_double_clap_window_sec: float = 0.85
    cooldown_sec: float = 3.0


class ClapDetector:
    """Captures microphone audio via sounddevice and detects two distinct claps."""

    def __init__(
        self,
        config: Optional[ClapDetectorConfig] = None,
        on_double_clap: Optional[Callable[[], None]] = None,
    ) -> None:
        self.config = config or ClapDetectorConfig()
        self.on_double_clap = on_double_clap

        self._lock = threading.Lock()
        self._enabled: bool = False  # Privacy: explicit user enable required
        self._stream: Any = None
        self.mic_status: str = "DISABLED"  # DISABLED, LISTENING, ERROR, UNAVAILABLE
        self.last_error: Optional[str] = None

        self._noise_floor_rms: float = 0.01
        self._first_clap_ts: Optional[float] = None
        self._last_clap_ts: float = -10.0
        self._last_wake_ts: float = -10.0
        self.wake_count: int = 0

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    def enable(self) -> Dict[str, Any]:
        """Explicitly enable microphone listening for double-clap wake-up."""
        with self._lock:
            if self._enabled and self._stream is not None:
                return self.get_state()
            self._enabled = True
            self.last_error = None
            try:
                import sounddevice as sd

                self._stream = sd.InputStream(
                    samplerate=self.config.sample_rate,
                    channels=1,
                    blocksize=self.config.block_size,
                    dtype="float32",
                    callback=self._audio_callback,
                )
                self._stream.start()
                self.mic_status = "LISTENING"
                logger.info("ClapDetector microphone listening started.")
            except Exception as exc:
                self._stream = None
                self._enabled = False
                self.mic_status = "ERROR"
                self.last_error = str(exc)
                logger.warning("ClapDetector failed to open microphone: %s", exc)
        return self.get_state()

    def disable(self) -> Dict[str, Any]:
        """Stop microphone capture and clear pending clap state."""
        with self._lock:
            self._enabled = False
            self._first_clap_ts = None
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:
                    pass
                self._stream = None
            self.mic_status = "DISABLED"
        return self.get_state()

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        if status:
            logger.debug("sounddevice status: %s", status)
        if not self._enabled:
            return
        mono = indata[:, 0] if indata.ndim > 1 else indata
        if self.process_audio_chunk(mono, timestamp=time.monotonic()):
            if self.on_double_clap is not None:
                try:
                    self.on_double_clap()
                except Exception as exc:
                    logger.warning("on_double_clap callback error: %s", exc)

    def process_audio_chunk(self, samples: np.ndarray, timestamp: float) -> bool:
        """Analyze one audio block for a double-clap impulse. Returns True on double-clap."""
        if not self._enabled or samples.size == 0:
            return False

        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        peak = float(np.max(np.abs(arr)))
        rms = float(np.sqrt(np.mean(arr * arr)))

        # Expire stale first clap outside timing window
        if (
            self._first_clap_ts is not None
            and (timestamp - self._first_clap_ts) > self.config.max_double_clap_window_sec
        ):
            self._first_clap_ts = None

        # Cooldown prevents repeated wake triggers
        if (timestamp - self._last_wake_ts) < self.config.cooldown_sec:
            self._update_noise_floor(rms)
            return False

        is_impulse = (
            peak >= self.config.peak_threshold
            and rms >= self.config.min_rms_threshold
            and rms >= (self._noise_floor_rms * self.config.rms_spike_ratio)
        )

        if not is_impulse:
            self._update_noise_floor(rms)
            return False

        # Debounce single-clap ringing
        if (timestamp - self._last_clap_ts) < self.config.min_clap_gap_sec:
            return False
        self._last_clap_ts = timestamp

        if self._first_clap_ts is None:
            self._first_clap_ts = timestamp
            return False

        gap = timestamp - self._first_clap_ts
        if self.config.min_clap_gap_sec <= gap <= self.config.max_double_clap_window_sec:
            self._first_clap_ts = None
            self._last_wake_ts = timestamp
            self.wake_count += 1
            return True

        self._first_clap_ts = timestamp
        return False

    def _update_noise_floor(self, rms: float) -> None:
        a = self.config.noise_floor_alpha
        self._noise_floor_rms = max(0.002, (1.0 - a) * self._noise_floor_rms + a * rms)

    def get_state(self) -> Dict[str, Any]:
        return {
            "enabled": self._enabled,
            "mic_status": self.mic_status,
            "last_error": self.last_error,
            "wake_count": self.wake_count,
            "peak_threshold": self.config.peak_threshold,
            "cooldown_sec": self.config.cooldown_sec,
        }
