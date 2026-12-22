"""Model evaluation engine with per-class metrics, confusion matrix, and diagnostics."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.custom_gestures.model_trainer import CustomModelTrainer, TrainedModelArtifact
from src.custom_gestures.preprocessing import DatasetSplit


@dataclass(frozen=True)
class ClassMetrics:
    """Per-class precision, recall, F1-score, and support."""

    label: str
    precision: float
    recall: float
    f1_score: float
    support: int


@dataclass(frozen=True)
class SplitMetrics:
    """Aggregate evaluation metrics on a single split (train, val, or test)."""

    split_name: str
    sample_count: int
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    per_class: Tuple[ClassMetrics, ...]
    confusion_matrix: List[List[int]]
    avg_inference_ms: float


@dataclass(frozen=True)
class EvaluationReport:
    """Comprehensive evaluation report distinguishing train, val, and test splits."""

    model_id: str
    model_name: str
    version: int
    algorithm: str
    classes: Tuple[str, ...]
    train_metrics: SplitMetrics
    val_metrics: Optional[SplitMetrics]
    test_metrics: Optional[SplitMetrics]
    confused_pairs: Tuple[Tuple[str, str, int], ...]
    overfitting_detected: bool
    warnings: Tuple[str, ...]
    evaluated_at: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize evaluation report to a JSON-ready dictionary."""
        return asdict(self)


class ModelEvaluator:
    """Evaluates trained custom gesture models across train/val/test splits."""

    def __init__(self, overfitting_gap_threshold: float = 0.15) -> None:
        """Initialize evaluator with overfitting detection threshold."""
        self.overfitting_gap_threshold = overfitting_gap_threshold

    def evaluate(
        self, artifact: TrainedModelArtifact, split: DatasetSplit
    ) -> EvaluationReport:
        """Evaluate a trained model artifact against a DatasetSplit."""
        bundle = CustomModelTrainer.load_bundle(artifact.model_path, artifact.sha256)
        estimator = bundle["estimator"]
        labels = [split.index_to_label[i] for i in sorted(split.index_to_label)]
        label_indices = sorted(split.index_to_label)

        train_m = self._eval_split(
            "train", estimator, split.X_train, split.y_train, label_indices, labels
        )
        val_m = (
            self._eval_split(
                "val", estimator, split.X_val, split.y_val, label_indices, labels
            )
            if len(split.X_val) > 0
            else None
        )
        test_m = (
            self._eval_split(
                "test", estimator, split.X_test, split.y_test, label_indices, labels
            )
            if len(split.X_test) > 0
            else None
        )

        ref_m = test_m or val_m
        confused = self._find_confused_pairs(ref_m.confusion_matrix, labels) if ref_m else ()
        warnings: List[str] = []
        overfitting = False

        if not split.split_by_session:
            warnings.append(
                "Dataset was not split by recording session; metrics may overestimate real-world generalization."
            )
        if ref_m is None:
            warnings.append("No validation or test split available; only training accuracy measured.")
        else:
            if ref_m.sample_count < 10:
                warnings.append(
                    f"Evaluation split is small ({ref_m.sample_count} samples); record more test sessions."
                )
            gap = train_m.accuracy - ref_m.accuracy
            if gap > self.overfitting_gap_threshold:
                overfitting = True
                warnings.append(
                    f"Potential overfitting: train={train_m.accuracy:.2%} vs {ref_m.split_name}={ref_m.accuracy:.2%}."
                )

        return EvaluationReport(
            model_id=artifact.model_id,
            model_name=artifact.model_name,
            version=artifact.version,
            algorithm=artifact.algorithm,
            classes=tuple(labels),
            train_metrics=train_m,
            val_metrics=val_m,
            test_metrics=test_m,
            confused_pairs=confused,
            overfitting_detected=overfitting,
            warnings=tuple(warnings),
            evaluated_at=datetime.now(timezone.utc).isoformat(),
        )

    @staticmethod
    def compare_models(reports: Sequence[EvaluationReport]) -> List[Dict[str, Any]]:
        """Rank evaluated model versions by test (or validation) F1-score."""
        rows = []
        for r in reports:
            ref = r.test_metrics or r.val_metrics or r.train_metrics
            rows.append(
                {
                    "model_id": r.model_id,
                    "model_name": r.model_name,
                    "version": r.version,
                    "algorithm": r.algorithm,
                    "eval_split": ref.split_name,
                    "accuracy": ref.accuracy,
                    "f1_macro": ref.f1_macro,
                    "avg_inference_ms": ref.avg_inference_ms,
                    "overfitting_detected": r.overfitting_detected,
                }
            )
        rows.sort(key=lambda item: (item["f1_macro"], item["accuracy"]), reverse=True)
        return rows

    @staticmethod
    def save_report(report: EvaluationReport, output_path: str) -> Path:
        """Save an evaluation report to disk as JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        return path

    @staticmethod
    def _eval_split(
        split_name: str,
        estimator: Any,
        X: np.ndarray,
        y_true: np.ndarray,
        label_indices: List[int],
        labels: List[str],
    ) -> SplitMetrics:
        start = time.perf_counter()
        y_pred = estimator.predict(X)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        avg_ms = round(elapsed_ms / max(len(X), 1), 4)

        acc = round(float(accuracy_score(y_true, y_pred)), 4)
        prec, rec, f1, sup = precision_recall_fscore_support(
            y_true, y_pred, labels=label_indices, zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred, labels=label_indices).tolist()

        per_class = tuple(
            ClassMetrics(
                label=labels[i],
                precision=round(float(prec[i]), 4),
                recall=round(float(rec[i]), 4),
                f1_score=round(float(f1[i]), 4),
                support=int(sup[i]),
            )
            for i in range(len(labels))
        )

        return SplitMetrics(
            split_name=split_name,
            sample_count=len(X),
            accuracy=acc,
            precision_macro=round(float(np.mean(prec)), 4),
            recall_macro=round(float(np.mean(rec)), 4),
            f1_macro=round(float(np.mean(f1)), 4),
            per_class=per_class,
            confusion_matrix=cm,
            avg_inference_ms=avg_ms,
        )

    @staticmethod
    def _find_confused_pairs(
        cm: List[List[int]], labels: List[str]
    ) -> Tuple[Tuple[str, str, int], ...]:
        pairs: List[Tuple[str, str, int]] = []
        for i, row in enumerate(cm):
            for j, count in enumerate(row):
                if i != j and count > 0:
                    pairs.append((labels[i], labels[j], int(count)))
        pairs.sort(key=lambda p: p[2], reverse=True)
        return tuple(pairs)
