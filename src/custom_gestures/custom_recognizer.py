"""Real-time custom gesture recognition integrated with Phase 2 & ModelRegistry."""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from src.custom_gestures.model_registry import ModelRegistry, ModelRegistryError
from src.custom_gestures.preprocessing import DatasetPreprocessor, PreprocessingConfig
from src.recognition.gesture_classifier import HandGestureSummary, UnifiedGestureOutput
from src.tracking.landmark_tracker import HandLandmarks, TrackedHandsFrame

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CustomPrediction:
    """Single custom-model prediction result."""

    target: str  # "Left", "Right", or "Combined"
    gesture: str
    confidence: float
    detected: bool
    model_id: Optional[str]
    gesture_type: str  # "static" or "dynamic"
    hand_mode: str  # "single_hand" or "dual_hand"
    latency_ms: float


@dataclass(frozen=True)
class CustomRecognitionFrame:
    """Custom recognition results across Left, Right, and Dual-Hand slots."""

    left: Optional[CustomPrediction]
    right: Optional[CustomPrediction]
    dual_hand: Optional[CustomPrediction]
    active: bool


class CustomGestureRecognizer:
    """Runs real-time inference using active custom models from ModelRegistry."""

    def __init__(
        self,
        registry: ModelRegistry,
        confidence_threshold: float = 0.65,
        history_size: int = 50,
    ) -> None:
        """Initialize recognizer with ModelRegistry and confidence threshold."""
        self.registry = registry
        self.confidence_threshold = confidence_threshold
        self.enabled: bool = True
        self._active_bundles: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._preprocessors: Dict[Tuple[str, str], DatasetPreprocessor] = {}
        self._seq_buffers: Dict[str, Deque[Tuple[Optional[np.ndarray], Optional[np.ndarray]]]] = {
            "Left": deque(maxlen=32),
            "Right": deque(maxlen=32),
            "Dual": deque(maxlen=32),
        }
        self.history: Deque[CustomPrediction] = deque(maxlen=history_size)

    def refresh_active_models(self) -> int:
        """Load all currently active models from ModelRegistry. Returns count loaded."""
        self._active_bundles.clear()
        self._preprocessors.clear()
        slots = (
            ("static", "single_hand"),
            ("dynamic", "single_hand"),
            ("static", "dual_hand"),
            ("dynamic", "dual_hand"),
        )
        loaded = 0
        for g_type, h_mode in slots:
            rec = self.registry.get_active_model(g_type, h_mode)
            if rec is None:
                continue
            try:
                bundle = self.registry.load_model(rec.model_id)
                self._active_bundles[(g_type, h_mode)] = bundle
                prep_cfg = bundle.get("preprocessing_config") or PreprocessingConfig()
                self._preprocessors[(g_type, h_mode)] = DatasetPreprocessor(prep_cfg)
                loaded += 1
            except ModelRegistryError as exc:
                logger.error("Failed to load active model '%s': %s", rec.model_id, exc)
        return loaded

    def activate_model(self, model_id: str) -> None:
        """Activate a specific model in the registry and refresh loaded bundles."""
        self.registry.activate_model(model_id)
        self.refresh_active_models()

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable custom gesture recognition without unloading models."""
        self.enabled = enabled
        if not enabled:
            self.reset_buffers()

    def reset_buffers(self) -> None:
        """Clear temporal sliding-window buffers."""
        for buf in self._seq_buffers.values():
            buf.clear()

    def predict(self, tracked_frame: TrackedHandsFrame) -> CustomRecognitionFrame:
        """Run custom gesture recognition on a TrackedHandsFrame."""
        if not self.enabled or not self._active_bundles:
            return CustomRecognitionFrame(
                left=None, right=None, dual_hand=None, active=False
            )

        left_arr = self._to_array(tracked_frame.left_hand)
        right_arr = self._to_array(tracked_frame.right_hand)

        # Update temporal buffers
        self._append_buffer("Left", left_arr, None)
        self._append_buffer("Right", None, right_arr)
        self._append_buffer(
            "Dual",
            left_arr if (left_arr is not None and right_arr is not None) else None,
            right_arr if (left_arr is not None and right_arr is not None) else None,
        )

        left_pred = self._predict_single_hand("Left", left_arr)
        right_pred = self._predict_single_hand("Right", right_arr)
        dual_pred = self._predict_dual_hand(left_arr, right_arr)

        for p in (left_pred, right_pred, dual_pred):
            if p is not None and p.detected:
                self.history.append(p)

        return CustomRecognitionFrame(
            left=left_pred,
            right=right_pred,
            dual_hand=dual_pred,
            active=True,
        )

    def merge_with_phase2(
        self,
        phase2_output: UnifiedGestureOutput,
        custom_frame: CustomRecognitionFrame,
        prefer_custom: bool = True,
    ) -> UnifiedGestureOutput:
        """Combine Phase 2 predefined output with Phase 3 custom predictions.

        Hierarchy when prefer_custom=True:
          1. Detected custom gesture (confidence >= threshold)
          2. Phase 2 predefined gesture
          3. Unknown
        """
        if not custom_frame.active or not prefer_custom:
            return phase2_output

        left_summary = self._override_hand_summary(
            phase2_output.left_hand, custom_frame.left
        )
        right_summary = self._override_hand_summary(
            phase2_output.right_hand, custom_frame.right
        )

        combined = phase2_output.combined_gesture
        if custom_frame.dual_hand is not None and custom_frame.dual_hand.detected:
            combined = type(combined)(
                left_gesture=combined.left_gesture,
                right_gesture=combined.right_gesture,
                name=custom_frame.dual_hand.gesture,
                active_relations=(custom_frame.dual_hand.gesture,)
                + tuple(
                    r
                    for r in combined.active_relations
                    if r != custom_frame.dual_hand.gesture
                ),
                relative_position=combined.relative_position,
                inter_hand_distance=combined.inter_hand_distance,
                detected=True,
                confidence=custom_frame.dual_hand.confidence,
            )

        return UnifiedGestureOutput(
            timestamp=phase2_output.timestamp,
            hands_detected=phase2_output.hands_detected,
            combined_finger_count=phase2_output.combined_finger_count,
            left_hand=left_summary,
            right_hand=right_summary,
            combined_gesture=combined,
            processing_time_ms=phase2_output.processing_time_ms,
        )

    def _predict_single_hand(
        self, side: str, arr: Optional[np.ndarray]
    ) -> Optional[CustomPrediction]:
        if arr is None:
            return None

        # Prioritize dynamic single-hand if active & buffer full, else static single-hand
        dyn_key = ("dynamic", "single_hand")
        if dyn_key in self._active_bundles:
            bundle = self._active_bundles[dyn_key]
            prep = self._preprocessors[dyn_key]
            seq_len = prep.config.sequence_length
            buf = self._seq_buffers[side]
            if len(buf) >= seq_len:
                recent = list(buf)[-seq_len:]
                seq_arr = np.stack(
                    [r[0] if side == "Left" else r[1] for r in recent], axis=0
                )
                feat = prep.featurize_arrays(
                    seq_arr,
                    np.full_like(seq_arr, np.nan),
                    gesture_type="dynamic",
                    hand_mode="single_hand",
                )
                pred = self._infer_bundle(side, bundle, feat, "dynamic", "single_hand")
                if pred.detected:
                    return pred

        stat_key = ("static", "single_hand")
        if stat_key in self._active_bundles:
            bundle = self._active_bundles[stat_key]
            prep = self._preprocessors[stat_key]
            feat = prep.extract_frame_features(arr, None, dual_hand=False)
            return self._infer_bundle(side, bundle, feat, "static", "single_hand")

        return None

    def _predict_dual_hand(
        self, left_arr: Optional[np.ndarray], right_arr: Optional[np.ndarray]
    ) -> Optional[CustomPrediction]:
        if left_arr is None or right_arr is None:
            return None

        dyn_key = ("dynamic", "dual_hand")
        if dyn_key in self._active_bundles:
            bundle = self._active_bundles[dyn_key]
            prep = self._preprocessors[dyn_key]
            seq_len = prep.config.sequence_length
            buf = self._seq_buffers["Dual"]
            if len(buf) >= seq_len:
                recent = list(buf)[-seq_len:]
                l_seq = np.stack([r[0] for r in recent], axis=0)
                r_seq = np.stack([r[1] for r in recent], axis=0)
                feat = prep.featurize_arrays(
                    l_seq, r_seq, gesture_type="dynamic", hand_mode="dual_hand"
                )
                pred = self._infer_bundle("Combined", bundle, feat, "dynamic", "dual_hand")
                if pred.detected:
                    return pred

        stat_key = ("static", "dual_hand")
        if stat_key in self._active_bundles:
            bundle = self._active_bundles[stat_key]
            prep = self._preprocessors[stat_key]
            feat = prep.extract_frame_features(left_arr, right_arr, dual_hand=True)
            return self._infer_bundle("Combined", bundle, feat, "static", "dual_hand")

        return None

    def _infer_bundle(
        self,
        target: str,
        bundle: Dict[str, Any],
        feat: np.ndarray,
        gesture_type: str,
        hand_mode: str,
    ) -> CustomPrediction:
        start = time.perf_counter()
        estimator = bundle["estimator"]
        x_in = feat.reshape(1, -1)

        if hasattr(estimator, "predict_proba"):
            probs = estimator.predict_proba(x_in)[0]
            best_pos = int(np.argmax(probs))
            conf = float(probs[best_pos])
            classes = getattr(estimator, "classes_", None)
            cls_idx = int(classes[best_pos]) if classes is not None else best_pos
        else:
            cls_idx = int(estimator.predict(x_in)[0])
            conf = 0.75

        label = bundle["index_to_label"].get(cls_idx, "unknown")
        detected = conf >= self.confidence_threshold and label != "unknown"
        latency = round((time.perf_counter() - start) * 1000.0, 3)

        return CustomPrediction(
            target=target,
            gesture=label if detected else "unknown",
            confidence=round(conf, 3),
            detected=detected,
            model_id=bundle.get("model_id"),
            gesture_type=gesture_type,
            hand_mode=hand_mode,
            latency_ms=latency,
        )

    def _append_buffer(
        self,
        key: str,
        left: Optional[np.ndarray],
        right: Optional[np.ndarray],
    ) -> None:
        if left is None and right is None:
            self._seq_buffers[key].clear()
            return
        self._seq_buffers[key].append((left, right))

    @staticmethod
    def _to_array(hand: Optional[HandLandmarks]) -> Optional[np.ndarray]:
        if hand is None:
            return None
        return np.array([lm.normalized for lm in hand.landmarks], dtype=np.float32)

    @staticmethod
    def _override_hand_summary(
        summary: Optional[HandGestureSummary],
        custom_pred: Optional[CustomPrediction],
    ) -> Optional[HandGestureSummary]:
        if summary is None or custom_pred is None or not custom_pred.detected:
            return summary
        return HandGestureSummary(
            hand=summary.hand,
            finger_count=summary.finger_count,
            gesture=custom_pred.gesture,
            gesture_type=f"custom_{custom_pred.gesture_type}",
            confidence=custom_pred.confidence,
            finger_states=summary.finger_states,
            palm_facing=summary.palm_facing,
            static_gesture=summary.static_gesture,
            dynamic_gesture=summary.dynamic_gesture,
        )
