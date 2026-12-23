"""AI performance optimization helpers and genuine latency benchmarking."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict

import numpy as np

from src.intelligence.gesture_intelligence import GestureIntelligenceEngine
from src.intelligence.prediction_optimizer import OptimizedPredictionEngine
from src.recognition.gesture_classifier import UnifiedGestureClassifier
from src.tracking.landmark_tracker import HandLandmarks, LandmarkPoint, TrackedHandsFrame


def normalize_landmarks_fast(coords: np.ndarray) -> np.ndarray:
    """Vectorized translation + scale normalization for (21, 3) landmarks."""
    arr = np.asarray(coords, dtype=np.float32)
    if arr.shape != (21, 3):
        raise ValueError(f"Expected shape (21, 3), got {arr.shape}.")
    centered = arr - arr[0:1, :]
    scale = float(np.linalg.norm(centered[9, :2]))
    if scale < 1e-6:
        scale = float(np.max(np.linalg.norm(centered[:, :2], axis=1)))
    if scale < 1e-6:
        return centered
    return centered / scale


@dataclass(frozen=True)
class BenchmarkResult:
    """Measured latency and throughput for the intelligence pipeline."""

    iterations: int
    total_ms: float
    avg_latency_ms: float
    estimated_throughput_fps: float
    normalization_avg_us: float


def run_intelligence_benchmark(iterations: int = 100) -> BenchmarkResult:
    """Benchmark actual UnifiedGestureClassifier + Intelligence + Optimizer latency."""
    if iterations <= 0:
        raise ValueError("iterations must be positive.")

    classifier = UnifiedGestureClassifier()
    intel = GestureIntelligenceEngine()
    optimizer = OptimizedPredictionEngine()

    pts = tuple(
        LandmarkPoint(
            landmark_id=i,
            x=0.5 + 0.01 * (i % 5),
            y=0.5 - 0.02 * (i // 5),
            z=0.0,
            pixel_x=int((0.5 + 0.01 * (i % 5)) * 640),
            pixel_y=int((0.5 - 0.02 * (i // 5)) * 480),
        )
        for i in range(21)
    )
    hand = HandLandmarks(
        hand_index=0,
        handedness="Right",
        confidence=0.95,
        landmarks=pts,
    )
    frame = TrackedHandsFrame(hands=(hand,))

    arr = np.asarray([(p.x, p.y, p.z) for p in pts], dtype=np.float32)
    t_norm_0 = time.perf_counter()
    for _ in range(iterations):
        _ = normalize_landmarks_fast(arr)
    norm_us = ((time.perf_counter() - t_norm_0) * 1_000_000.0) / iterations

    t0 = time.perf_counter()
    for idx in range(iterations):
        ts = 1.0 + idx * 0.033
        raw = classifier.classify(frame, timestamp=ts)
        enhanced = intel.enhance(raw, active_mode="recognition")
        _ = optimizer.optimize(enhanced.output)
    total_ms = (time.perf_counter() - t0) * 1000.0
    avg_ms = total_ms / iterations
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    return BenchmarkResult(
        iterations=iterations,
        total_ms=round(total_ms, 2),
        avg_latency_ms=round(avg_ms, 3),
        estimated_throughput_fps=round(fps, 1),
        normalization_avg_us=round(norm_us, 2),
    )


def benchmark_dict(iterations: int = 100) -> Dict[str, float | int]:
    """Run benchmark and return JSON-serializable summary."""
    res = run_intelligence_benchmark(iterations=iterations)
    return {
        "iterations": res.iterations,
        "total_ms": res.total_ms,
        "avg_latency_ms": res.avg_latency_ms,
        "estimated_throughput_fps": res.estimated_throughput_fps,
        "normalization_avg_us": res.normalization_avg_us,
    }
