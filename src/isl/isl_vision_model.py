"""Loader, preprocessing adapter, and inference wrapper for ISL-Vision A-Z."""

from __future__ import annotations

import hashlib
import json
import time
import warnings
from collections import Counter, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Deque, Optional

import numpy as np

from src.tracking.landmark_tracker import TrackedHandsFrame

LABELS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
FEATURE_COUNT = 127
DEFAULT_MODEL_DIR = Path("models/pretrained/isl")


class ISLVisionLoadError(RuntimeError):
    """Raised when an ISL-Vision artifact is missing, invalid, or incompatible."""


@dataclass(frozen=True)
class ISLVisionPrediction:
    letter: str
    confidence: float
    inference_latency_ms: float
    status: str
    hand_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_isl_vision_features(frame: TrackedHandsFrame) -> Optional[np.ndarray]:
    """Match upstream's 127 values: two-hand bit + Left/Right 21x(x,y,z)."""
    if not frame.hands:
        return None

    # Upstream alphabetically sorts handedness labels, placing Left before Right.
    hands = sorted(frame.hands, key=lambda hand: hand.handedness)
    features = np.full(FEATURE_COUNT, -1.0, dtype=np.float32)
    features[0] = 1.0 if len(hands) == 2 else 0.0
    offset = 1
    for slot in range(2):
        if slot < len(hands):
            points = hands[slot].landmarks
            if len(points) != 21:
                raise ValueError(f"Expected 21 landmarks, received {len(points)}")
            features[offset : offset + 63] = np.asarray(
                [(point.x, point.y, point.z) for point in points], dtype=np.float32
            ).reshape(-1)
        offset += 63
    return features.reshape(1, FEATURE_COUNT)


class ISLVisionModel:
    """Lazily loads the verified upstream Keras checkpoint and scaler."""

    MODEL_NAME = "ISL-Vision alphabet FFNN"
    VERSION = "19adb570d188"

    def __init__(self, model_dir: Path | str = DEFAULT_MODEL_DIR, min_confidence: float = 0.55) -> None:
        self.model_dir = Path(model_dir)
        self.min_confidence = float(min_confidence)
        self.model: Any = None
        self.scaler: Any = None
        self.last_error: Optional[str] = None
        self._history: Deque[str] = deque(maxlen=5)

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.scaler is not None

    def get_status(self) -> dict[str, Any]:
        metadata_path = self.model_dir / "model_metadata.json"
        metadata: dict[str, Any] = {}
        if metadata_path.exists():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
        model_path = self.model_dir / metadata.get("checkpoint_filename", "isl_vision_alphabet.keras")
        scaler_path = self.model_dir / metadata.get("scaler_filename", "isl_vision_scaler.pkl")
        return {
            "model_name": self.MODEL_NAME,
            "version": self.VERSION,
            "loaded": self.is_loaded,
            "status": "LOADED" if self.is_loaded else ("CHECKPOINT_MISSING" if not model_path.exists() or not scaler_path.exists() else "UNLOADED"),
            "checkpoint_path": str(model_path),
            "scaler_path": str(scaler_path),
            "last_error": self.last_error,
        }

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def load(self) -> None:
        """Verify official-artifact hashes and load TensorFlow only on demand."""
        try:
            metadata_path = self.model_dir / "model_metadata.json"
            if not metadata_path.exists():
                raise ISLVisionLoadError(f"Missing artifact manifest: {metadata_path}")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            model_path = self.model_dir / metadata["checkpoint_filename"]
            scaler_path = self.model_dir / metadata["scaler_filename"]
            for path, key in ((model_path, "checkpoint_sha256"), (scaler_path, "scaler_sha256")):
                if not path.is_file():
                    raise ISLVisionLoadError(f"Missing model artifact: {path}")
                if self._sha256(path).lower() != str(metadata[key]).lower():
                    raise ISLVisionLoadError(f"SHA-256 mismatch for {path}; refusing to load it")

            try:
                import joblib
                from tensorflow.keras.models import load_model
            except ImportError as exc:
                raise ISLVisionLoadError(
                    "ISL-Vision needs TensorFlow and joblib. Install requirements.txt before loading it."
                ) from exc

            model = load_model(model_path, compile=False)
            scaler = joblib.load(scaler_path)
            input_shape = tuple(model.input_shape)
            output_shape = tuple(model.output_shape)
            if input_shape[-1] != FEATURE_COUNT or output_shape[-1] != len(LABELS):
                raise ISLVisionLoadError(
                    f"Unexpected checkpoint shapes {input_shape} -> {output_shape}; expected 127 -> 26"
                )
            if int(getattr(scaler, "n_features_in_", -1)) != FEATURE_COUNT:
                raise ISLVisionLoadError("Scaler does not accept the expected 127-value representation")
            self.model, self.scaler = model, scaler
            self.last_error = None
            self._history.clear()
        except Exception as exc:
            self.model = self.scaler = None
            self.last_error = str(exc)
            if isinstance(exc, ISLVisionLoadError):
                raise
            raise ISLVisionLoadError(str(exc)) from exc

    def unload(self) -> None:
        self.model = self.scaler = None
        self._history.clear()

    def predict(self, frame: TrackedHandsFrame) -> ISLVisionPrediction:
        features = build_isl_vision_features(frame)
        if features is None:
            self._history.clear()
            return ISLVisionPrediction("UNKNOWN", 0.0, 0.0, "NO_HAND", 0)
        if not self.is_loaded:
            return ISLVisionPrediction("UNKNOWN", 0.0, 0.0, "UNLOADED", len(frame.hands))

        start = time.perf_counter()
        # Upstream serialized StandardScaler was fitted with DataFrame columns,
        # while our exact feature contract is represented as a NumPy row.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="X does not have valid feature names.*", category=UserWarning
            )
            scaled = self.scaler.transform(features)
        probabilities = np.asarray(self.model.predict(scaled, verbose=0))[0]
        latency = round((time.perf_counter() - start) * 1000.0, 3)
        index = int(np.argmax(probabilities))
        confidence = float(probabilities[index])
        if not np.isfinite(confidence) or confidence < self.min_confidence:
            self._history.clear()
            return ISLVisionPrediction("UNKNOWN", confidence if np.isfinite(confidence) else 0.0, latency, "UNCERTAIN", len(frame.hands))

        letter = LABELS[index]
        self._history.append(letter)
        stable = Counter(self._history).most_common(1)[0]
        if stable[1] < 3:
            return ISLVisionPrediction("UNKNOWN", confidence, latency, "STABILIZING", len(frame.hands))
        return ISLVisionPrediction(stable[0], confidence, latency, "PREDICTED", len(frame.hands))
