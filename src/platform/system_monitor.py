"""System monitoring (CPU, RAM, optional NVIDIA GPU) with hysteresis TTS alerts."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import psutil

from src.isl.tts_engine import ISLTTSController

logger = logging.getLogger(__name__)


@dataclass
class SystemMonitorConfig:
    """Thresholds, hysteresis, and cooldowns for voice load alerts."""

    high_threshold_pct: float = 85.0
    recovery_threshold_pct: float = 70.0
    alert_cooldown_sec: float = 45.0


class SystemMonitor:
    """Monitors CPU, RAM, and optional NVIDIA GPU safely with transition-based TTS."""

    def __init__(
        self,
        tts: Optional[ISLTTSController] = None,
        config: Optional[SystemMonitorConfig] = None,
    ) -> None:
        self._tts = tts
        self.config = config or SystemMonitorConfig()
        self._nvml_initialized: bool = False
        self._nvml: Any = None
        self._gpu_error: Optional[str] = None
        self._high_alert_active: bool = False
        self._last_alert_ts: float = -100.0
        self.last_alert_message: Optional[str] = None

        self._init_nvml()

    def _init_nvml(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._nvml_initialized = True
            self._gpu_error = None
        except Exception as exc:
            self._nvml = None
            self._nvml_initialized = False
            self._gpu_error = str(exc)

    def shutdown(self) -> None:
        if self._nvml_initialized and self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_initialized = False

    def _sample_gpu(self) -> Dict[str, Any]:
        if not self._nvml_initialized or self._nvml is None:
            return {
                "available": False,
                "name": None,
                "utilization_pct": None,
                "memory_used_mb": None,
                "memory_total_mb": None,
                "temperature_c": None,
                "reason": self._gpu_error or "NVIDIA GPU unavailable",
            }
        try:
            handle = self._nvml.nvmlDeviceGetHandleByIndex(0)
            name = self._nvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            util = self._nvml.nvmlDeviceGetUtilizationRates(handle)
            mem = self._nvml.nvmlDeviceGetMemoryInfo(handle)
            try:
                temp = int(
                    self._nvml.nvmlDeviceGetTemperature(
                        handle, self._nvml.NVML_TEMPERATURE_GPU
                    )
                )
            except Exception:
                temp = None
            return {
                "available": True,
                "name": str(name),
                "utilization_pct": float(util.gpu),
                "memory_used_mb": round(mem.used / (1024 * 1024), 1),
                "memory_total_mb": round(mem.total / (1024 * 1024), 1),
                "temperature_c": temp,
                "reason": None,
            }
        except Exception as exc:
            return {
                "available": False,
                "name": None,
                "utilization_pct": None,
                "memory_used_mb": None,
                "memory_total_mb": None,
                "temperature_c": None,
                "reason": str(exc),
            }

    def sample(
        self,
        *,
        now: Optional[float] = None,
        cpu_override: Optional[float] = None,
        ram_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Collect CPU, RAM, and optional GPU metrics and evaluate transition alerts."""
        ts = time.monotonic() if now is None else now
        cpu_pct = float(
            cpu_override if cpu_override is not None else psutil.cpu_percent(interval=None)
        )
        vm = psutil.virtual_memory()
        ram_pct = float(ram_override if ram_override is not None else vm.percent)
        proc = psutil.Process(os.getpid())
        proc_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
        gpu = self._sample_gpu()

        peak_load = max(cpu_pct, ram_pct)
        self._evaluate_alerts(peak_load, cpu_pct, ram_pct, ts)

        return {
            "cpu_percent": round(cpu_pct, 1),
            "ram_percent": round(ram_pct, 1),
            "ram_used_gb": round(vm.used / (1024**3), 2),
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "process_memory_mb": proc_mb,
            "gpu": gpu,
            "high_alert_active": self._high_alert_active,
            "last_alert_message": self.last_alert_message,
        }

    def _evaluate_alerts(
        self, peak_load: float, cpu_pct: float, ram_pct: float, ts: float
    ) -> None:
        if (ts - self._last_alert_ts) < self.config.alert_cooldown_sec:
            return
        if not self._high_alert_active and peak_load >= self.config.high_threshold_pct:
            self._high_alert_active = True
            self._last_alert_ts = ts
            msg = f"Warning: high system load detected. CPU {cpu_pct:.0f} percent, memory {ram_pct:.0f} percent."
            self.last_alert_message = msg
            if self._tts is not None:
                self._tts.speak(msg, is_confirmed=True)
        elif self._high_alert_active and peak_load <= self.config.recovery_threshold_pct:
            self._high_alert_active = False
            self._last_alert_ts = ts
            msg = "System load has returned to normal."
            self.last_alert_message = msg
            if self._tts is not None:
                self._tts.speak(msg, is_confirmed=True)
