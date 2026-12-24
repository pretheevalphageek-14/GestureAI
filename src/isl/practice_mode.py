"""ISL Practice Mode: interactive A-Z practice using verified ISLVisionModel."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from src.isl.isl_vision_model import ISLVisionModel, ISLVisionPrediction, LABELS


@dataclass(frozen=True)
class PracticeAttemptRecord:
    """Recorded signing attempt in ISL Practice Mode."""

    target_letter: str
    predicted_letter: str
    model_confidence: float
    matched: bool
    status: str
    feedback: str
    timestamp: float


class ISLPracticeController:
    """Interactive alphabet learning and practice controller."""

    def __init__(
        self,
        vision_model: ISLVisionModel,
        prep_duration_sec: float = 2.0,
        min_confidence: float = 0.60,
    ) -> None:
        self._model = vision_model
        self.prep_duration_sec = prep_duration_sec
        self.min_confidence = min_confidence

        self.active: bool = False
        self.target_letter: str = "A"
        self.phase: str = "idle"  # "idle", "preparing", "capturing", "result"
        self._prep_started_ts: float = 0.0
        self.last_attempt: Optional[PracticeAttemptRecord] = None
        self.history: List[PracticeAttemptRecord] = []

    def get_supported_letters(self) -> List[str]:
        """Return only the letters supported by the loaded verified model."""
        if not self._model.is_loaded:
            return []
        return list(LABELS)

    def start_session(self, target_letter: str = "A", now: Optional[float] = None) -> Dict[str, Any]:
        if not self._model.is_loaded:
            raise RuntimeError(
                "Verified ISL A-Z model checkpoint is not loaded. Load ISLVisionModel before starting practice."
            )
        clean = target_letter.strip().upper()
        if clean not in LABELS:
            raise ValueError(f"Letter '{clean}' is not in the loaded model's supported vocabulary.")
        self.active = True
        self.target_letter = clean
        self.phase = "preparing"
        self._prep_started_ts = time.monotonic() if now is None else now
        self.last_attempt = None
        return self.get_state(now=now)

    def retry(self, now: Optional[float] = None) -> Dict[str, Any]:
        return self.start_session(self.target_letter, now=now)

    def stop(self) -> Dict[str, Any]:
        self.active = False
        self.phase = "idle"
        return self.get_state()

    def evaluate_prediction(
        self,
        prediction: ISLVisionPrediction,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Evaluate a real model prediction against the target letter without fabricating results."""
        ts = time.monotonic() if now is None else now
        if not self.active:
            return self.get_state(now=ts)

        if self.phase == "preparing":
            if (ts - self._prep_started_ts) < self.prep_duration_sec:
                return self.get_state(now=ts)
            self.phase = "capturing"

        if self.phase != "capturing":
            return self.get_state(now=ts)

        if prediction.status != "PREDICTED":
            return self.get_state(now=ts)

        matched = (
            prediction.letter.upper() == self.target_letter
            and prediction.confidence >= self.min_confidence
        )
        if matched:
            feedback = f"Matched '{self.target_letter}' (model confidence {prediction.confidence * 100:.1f}%; not a signing accuracy score)."
        elif prediction.confidence < self.min_confidence:
            feedback = f"Low model confidence ({prediction.confidence * 100:.1f}%). Hold the sign steady and retry."
        else:
            feedback = f"Model predicted '{prediction.letter}' instead of '{self.target_letter}'. Adjust hand shape and retry."

        record = PracticeAttemptRecord(
            target_letter=self.target_letter,
            predicted_letter=prediction.letter,
            model_confidence=round(float(prediction.confidence), 4),
            matched=matched,
            status=prediction.status,
            feedback=feedback,
            timestamp=ts,
        )
        self.last_attempt = record
        self.history.append(record)
        if len(self.history) > 50:
            self.history = self.history[-50:]
        self.phase = "result"
        return self.get_state(now=ts)

    def get_state(self, now: Optional[float] = None) -> Dict[str, Any]:
        ts = time.monotonic() if now is None else now
        prep_remaining = 0.0
        if self.phase == "preparing":
            prep_remaining = max(0.0, self.prep_duration_sec - (ts - self._prep_started_ts))
            if prep_remaining == 0.0:
                self.phase = "capturing"
        return {
            "active": self.active,
            "model_loaded": self._model.is_loaded,
            "supported_letters": self.get_supported_letters(),
            "target_letter": self.target_letter,
            "phase": self.phase,
            "prep_remaining_sec": round(prep_remaining, 2),
            "last_attempt": asdict(self.last_attempt) if self.last_attempt else None,
            "history": [asdict(h) for h in self.history[-10:]],
            "note": "Model confidence reflects classifier score, not proof of signing correctness.",
        }
