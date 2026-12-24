"""Real-time Sanket ISL Transformer inference engine."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch

from src.isl.sanket_adapter import SanketHolisticAdapter
from src.isl.sanket_model import SanketModelLoader


@dataclass(frozen=True)
class SanketPrediction:
    """Structured inference output from the Sanket ISL Transformer."""

    sign_label: str
    class_index: int
    confidence: float
    hand_status: str
    model_version: str
    inference_latency_ms: float
    recognition_status: str  # "PREDICTED", "UNCERTAIN", "COLLECTING", "UNLOADED", "NO_SHOULDERS"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SanketISLInferenceEngine:
    """Runs temporal sequence inference on Sanket SignTransformer."""

    def __init__(
        self,
        loader: Optional[SanketModelLoader] = None,
        adapter: Optional[SanketHolisticAdapter] = None,
        min_confidence: float = 0.55,
    ) -> None:
        self.loader = loader or SanketModelLoader()
        self.adapter = adapter or SanketHolisticAdapter()
        self.min_confidence = min_confidence
        self.last_prediction: Optional[SanketPrediction] = None

    def _hand_status(self) -> str:
        if self.adapter.last_left_detected and self.adapter.last_right_detected:
            return "both"
        if self.adapter.last_left_detected:
            return "left"
        if self.adapter.last_right_detected:
            return "right"
        if self.adapter.last_pose_detected:
            return "pose_only"
        return "none"

    def infer_tensors(
        self,
        landmarks: torch.Tensor,
        mask: torch.Tensor,
        lengths: torch.Tensor,
    ) -> SanketPrediction:
        """Run model forward pass on already-prepared tensors."""
        bundle = self.loader.bundle
        if bundle is None:
            pred = SanketPrediction(
                sign_label="none",
                class_index=-1,
                confidence=0.0,
                hand_status=self._hand_status(),
                model_version="v0.4.0",
                inference_latency_ms=0.0,
                recognition_status="UNLOADED",
            )
            self.last_prediction = pred
            return pred

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = bundle.model(
                landmarks.to(bundle.device),
                mask.to(bundle.device),
                lengths.to(bundle.device),
            )
            probs = torch.softmax(logits, dim=-1)[0]
            best_idx = int(torch.argmax(probs).item())
            conf = float(probs[best_idx].item())
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if conf < self.min_confidence:
            pred = SanketPrediction(
                sign_label="unknown",
                class_index=best_idx,
                confidence=round(conf, 4),
                hand_status=self._hand_status(),
                model_version=str(bundle.metadata.get("version", "v0.4.0")),
                inference_latency_ms=latency_ms,
                recognition_status="UNCERTAIN",
            )
        else:
            pred = SanketPrediction(
                sign_label=bundle.labels[best_idx],
                class_index=best_idx,
                confidence=round(conf, 4),
                hand_status=self._hand_status(),
                model_version=str(bundle.metadata.get("version", "v0.4.0")),
                inference_latency_ms=latency_ms,
                recognition_status="PREDICTED",
            )
        self.last_prediction = pred
        return pred

    def process_bgr_frame(self, frame_bgr: np.ndarray) -> SanketPrediction:
        """Extract Holistic landmarks, update sequence buffer, and run inference."""
        if not self.loader.is_loaded:
            pred = SanketPrediction(
                sign_label="none",
                class_index=-1,
                confidence=0.0,
                hand_status="none",
                model_version="v0.4.0",
                inference_latency_ms=0.0,
                recognition_status="UNLOADED",
            )
            self.last_prediction = pred
            return pred

        self.adapter.process_bgr_frame(frame_bgr)
        try:
            inputs = self.adapter.build_model_inputs(normalize=True)
        except ValueError:
            pred = SanketPrediction(
                sign_label="none",
                class_index=-1,
                confidence=0.0,
                hand_status=self._hand_status(),
                model_version=str(self.loader.bundle.metadata.get("version", "v0.4.0"))
                if self.loader.bundle
                else "v0.4.0",
                inference_latency_ms=0.0,
                recognition_status="NO_SHOULDERS",
            )
            self.last_prediction = pred
            return pred

        if inputs is None:
            pred = SanketPrediction(
                sign_label="none",
                class_index=-1,
                confidence=0.0,
                hand_status=self._hand_status(),
                model_version=str(self.loader.bundle.metadata.get("version", "v0.4.0"))
                if self.loader.bundle
                else "v0.4.0",
                inference_latency_ms=0.0,
                recognition_status="COLLECTING",
            )
            self.last_prediction = pred
            return pred

        return self.infer_tensors(*inputs)
