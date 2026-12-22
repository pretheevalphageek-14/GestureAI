"""Rolling FPS counter for real-time vision performance monitoring."""

import time
from collections import deque
from typing import Callable, Deque


class FPSCounter:
    """Computes a smoothed frames-per-second value over a sliding window."""

    def __init__(
        self,
        window_size: int = 30,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        """Initialize the FPS counter.

        Args:
            window_size: Number of recent frame intervals to average.
            clock: Monotonic time source (injectable for deterministic tests).
        """
        if window_size <= 0:
            raise ValueError("window_size must be positive.")
        self._deltas: Deque[float] = deque(maxlen=window_size)
        self._clock = clock
        self._last_time: float | None = None

    def tick(self) -> float:
        """Record a frame timestamp and return the current smoothed FPS."""
        now = self._clock()
        if self._last_time is not None:
            delta = now - self._last_time
            if delta > 0.0:
                self._deltas.append(delta)
        self._last_time = now
        return self.fps

    @property
    def fps(self) -> float:
        """Return the current smoothed FPS, or 0.0 if insufficient samples."""
        if not self._deltas:
            return 0.0
        avg_delta = sum(self._deltas) / len(self._deltas)
        return 1.0 / avg_delta if avg_delta > 0.0 else 0.0
