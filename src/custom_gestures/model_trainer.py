"""Custom gesture model training engine using lightweight scikit-learn models."""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.custom_gestures.preprocessing import DatasetSplit, PreprocessingConfig


class TrainingAlgorithm(str, Enum):
    """Supported lightweight classifiers for static and dynamic gesture features."""

    RANDOM_FOREST = "random_forest"
    SVM_RBF = "svm_rbf"
    KNN_COSINE = "knn_cosine"


class TrainingError(Exception):
    """Raised when model training fails validation or is cancelled."""


@dataclass(frozen=True)
class TrainingConfig:
    """Reproducible training hyperparameters."""

    algorithm: TrainingAlgorithm = TrainingAlgorithm.RANDOM_FOREST
    random_seed: int = 42
    n_estimators: int = 120
    svm_c: float = 2.0
    knn_neighbors: int = 3
    gesture_type: str = "static"
    hand_mode: str = "single_hand"


@dataclass(frozen=True)
class TrainedModelArtifact:
    """Metadata and integrity checksum for a serialized custom gesture model."""

    model_id: str
    model_name: str
    version: int
    algorithm: str
    gesture_type: str
    hand_mode: str
    classes: Tuple[str, ...]
    label_to_index: Dict[str, int]
    index_to_label: Dict[int, str]
    feature_dim: int
    preprocessing_config: PreprocessingConfig
    training_duration_sec: float
    train_accuracy: float
    val_accuracy: Optional[float]
    trained_at: str
    random_seed: int
    model_path: str
    sha256: str


class CustomModelTrainer:
    """Trains, validates, and serializes reproducible custom gesture models."""

    def __init__(self, models_dir: str = "models") -> None:
        """Initialize trainer with target model storage directory."""
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._cancel_requested = False

    def request_stop(self) -> None:
        """Request safe cancellation of an in-progress training run."""
        self._cancel_requested = True

    def train(
        self,
        split: DatasetSplit,
        model_name: str,
        config: Optional[TrainingConfig] = None,
        preprocessing_config: Optional[PreprocessingConfig] = None,
        version: int = 1,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> TrainedModelArtifact:
        """Train a model on a prepared DatasetSplit and save it safely."""
        self._cancel_requested = False
        cfg = config or TrainingConfig()
        prep_cfg = preprocessing_config or PreprocessingConfig()
        clean_name = model_name.strip()
        if not clean_name:
            raise TrainingError("model_name cannot be empty.")

        self._validate_split(split)
        if progress_callback:
            progress_callback("initializing", 0.1)

        if self._cancel_requested:
            raise TrainingError("Training cancelled before fitting.")

        estimator = self._build_estimator(cfg, n_train_samples=len(split.X_train))
        start = time.perf_counter()
        if progress_callback:
            progress_callback("fitting", 0.4)

        estimator.fit(split.X_train, split.y_train)
        if self._cancel_requested:
            raise TrainingError("Training cancelled by user.")

        duration = round(time.perf_counter() - start, 4)
        train_acc = round(float(estimator.score(split.X_train, split.y_train)), 4)
        val_acc: Optional[float] = None
        if len(split.X_val) > 0:
            val_acc = round(float(estimator.score(split.X_val, split.y_val)), 4)

        if progress_callback:
            progress_callback("saving", 0.85)

        model_id = f"mdl_{uuid.uuid4().hex[:12]}"
        safe_file = f"{clean_name.replace(' ', '_')}_v{version}_{model_id}.joblib"
        model_path = self.models_dir / safe_file

        bundle = {
            "estimator": estimator,
            "model_id": model_id,
            "model_name": clean_name,
            "version": version,
            "algorithm": cfg.algorithm.value,
            "gesture_type": cfg.gesture_type,
            "hand_mode": cfg.hand_mode,
            "label_to_index": dict(split.label_to_index),
            "index_to_label": dict(split.index_to_label),
            "feature_dim": int(split.X_train.shape[1]),
            "preprocessing_config": prep_cfg,
            "random_seed": cfg.random_seed,
        }
        joblib.dump(bundle, model_path, compress=3)
        checksum = self._sha256_file(model_path)

        if progress_callback:
            progress_callback("completed", 1.0)

        return TrainedModelArtifact(
            model_id=model_id,
            model_name=clean_name,
            version=version,
            algorithm=cfg.algorithm.value,
            gesture_type=cfg.gesture_type,
            hand_mode=cfg.hand_mode,
            classes=tuple(split.label_to_index.keys()),
            label_to_index=dict(split.label_to_index),
            index_to_label=dict(split.index_to_label),
            feature_dim=int(split.X_train.shape[1]),
            preprocessing_config=prep_cfg,
            training_duration_sec=duration,
            train_accuracy=train_acc,
            val_accuracy=val_acc,
            trained_at=datetime.now(timezone.utc).isoformat(),
            random_seed=cfg.random_seed,
            model_path=str(model_path),
            sha256=checksum,
        )

    @staticmethod
    def load_bundle(
        model_path: str, expected_sha256: Optional[str] = None
    ) -> Dict[str, Any]:
        """Load and validate a serialized model bundle."""
        path = Path(model_path)
        if not path.exists():
            raise TrainingError(f"Model file not found: {path}")
        if expected_sha256 is not None:
            actual = CustomModelTrainer._sha256_file(path)
            if actual != expected_sha256:
                raise TrainingError("Model file checksum verification failed.")

        bundle = joblib.load(path)
        required = {"estimator", "index_to_label", "feature_dim", "gesture_type", "hand_mode"}
        if not isinstance(bundle, dict) or not required.issubset(bundle.keys()):
            raise TrainingError("Invalid or corrupted model bundle structure.")
        return bundle

    @staticmethod
    def _validate_split(split: DatasetSplit) -> None:
        if len(split.X_train) == 0:
            raise TrainingError("Training split is empty.")
        unique_classes = np.unique(split.y_train)
        if len(unique_classes) < 2:
            raise TrainingError(
                "Training requires at least 2 distinct gesture classes in the training split."
            )
        if not np.all(np.isfinite(split.X_train)):
            raise TrainingError("Training features contain NaN or Inf values.")

    @staticmethod
    def _build_estimator(cfg: TrainingConfig, n_train_samples: int) -> Any:
        if cfg.algorithm == TrainingAlgorithm.RANDOM_FOREST:
            return RandomForestClassifier(
                n_estimators=cfg.n_estimators,
                random_state=cfg.random_seed,
                class_weight="balanced",
                n_jobs=1,
            )
        if cfg.algorithm == TrainingAlgorithm.SVM_RBF:
            return Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "svc",
                        SVC(
                            C=cfg.svm_c,
                            kernel="rbf",
                            probability=True,
                            class_weight="balanced",
                            random_state=cfg.random_seed,
                        ),
                    ),
                ]
            )
        if cfg.algorithm == TrainingAlgorithm.KNN_COSINE:
            k = min(cfg.knn_neighbors, max(1, n_train_samples))
            return Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("knn", KNeighborsClassifier(n_neighbors=k, metric="cosine")),
                ]
            )
        raise TrainingError(f"Unsupported algorithm: {cfg.algorithm}")

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()
