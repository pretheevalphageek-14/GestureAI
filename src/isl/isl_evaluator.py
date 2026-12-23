"""ISL model evaluation engine distinguishing train, val, test, and live sessions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from src.custom_gestures.model_evaluator import EvaluationReport, ModelEvaluator
from src.isl.isl_trainer import ISLTrainingResult


@dataclass(frozen=True)
class LiveWebcamEvalMetrics:
    """Real-world webcam evaluation metrics (kept separate from offline splits)."""

    sample_count: int
    accuracy: float
    f1_macro: float
    avg_latency_ms: float
    per_sign_accuracy: Dict[str, float]


@dataclass(frozen=True)
class ISLEvaluationSummary:
    """Unified ISL evaluation report with per-sign accuracy and scope notes."""

    offline_report: EvaluationReport
    per_sign_test_accuracy: Dict[str, float]
    live_metrics: Optional[LiveWebcamEvalMetrics]
    evaluation_scope_note: str


class ISLEvaluator:
    """Evaluates ISL models across unseen test sessions and real-world logs."""

    def __init__(self, overfitting_gap_threshold: float = 0.15) -> None:
        self._evaluator = ModelEvaluator(
            overfitting_gap_threshold=overfitting_gap_threshold
        )

    def evaluate_training_result(
        self,
        training_result: ISLTrainingResult,
        live_metrics: Optional[LiveWebcamEvalMetrics] = None,
    ) -> ISLEvaluationSummary:
        """Compute per-sign test accuracy and wrap EvaluationReport."""
        report = self._evaluator.evaluate(
            training_result.artifact, training_result.split
        )
        ref = report.test_metrics or report.val_metrics or report.train_metrics
        per_sign_acc: Dict[str, float] = {}
        for idx, label in enumerate(report.classes):
            row = ref.confusion_matrix[idx]
            total = sum(row)
            per_sign_acc[label] = (
                round(row[idx] / total, 4) if total > 0 else 0.0
            )

        note = (
            f"Offline metrics from '{ref.split_name}' split "
            f"(split_by_session={training_result.split.split_by_session}). "
            "Live webcam performance is tracked separately."
        )
        return ISLEvaluationSummary(
            offline_report=report,
            per_sign_test_accuracy=per_sign_acc,
            live_metrics=live_metrics,
            evaluation_scope_note=note,
        )

    @staticmethod
    def evaluate_live_session(
        y_true: Sequence[str],
        y_pred: Sequence[str],
        latencies_ms: Sequence[float],
    ) -> LiveWebcamEvalMetrics:
        """Measure actual real-world webcam session accuracy and latency."""
        if not y_true or len(y_true) != len(y_pred):
            raise ValueError("y_true and y_pred must be non-empty and equal length.")
        labels = sorted(set(y_true) | set(y_pred))
        acc = round(float(accuracy_score(y_true, y_pred)), 4)
        _, _, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )
        per_sign: Dict[str, float] = {}
        for lbl in sorted(set(y_true)):
            indices = [i for i, y in enumerate(y_true) if y == lbl]
            correct = sum(1 for i in indices if y_pred[i] == lbl)
            per_sign[lbl] = round(correct / len(indices), 4)

        avg_lat = (
            round(sum(latencies_ms) / len(latencies_ms), 3)
            if latencies_ms
            else 0.0
        )
        return LiveWebcamEvalMetrics(
            sample_count=len(y_true),
            accuracy=acc,
            f1_macro=round(float(f1), 4),
            avg_latency_ms=avg_lat,
            per_sign_accuracy=per_sign,
        )
