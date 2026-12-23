"""Static ISL sign recognition engine with orientation awareness and smoothing."""

from __future__ import annotations

from collections import Counter, deque
from typing import Any, Deque, Dict, Optional, Tuple

import numpy as np

from src.isl.isl_architecture import (
    ISLSignRegistry,
    SignCategory,
    SignDefinition,
    SignHandMode,
    SignMotionType,
)
from src.recognition.finger_detector import FingerState, FingerStateDetector
from src.recognition.orientation_detector import OrientationDetector
from src.tracking.landmark_tracker import TrackedHandsFrame


def register_isl_static_signs(registry: ISLSignRegistry) -> None:
    """Register baseline static ISL word signs in ISLSignRegistry."""
    specs = (
        ("isl_word_namaste", "NAMASTE", SignHandMode.DUAL_HAND, "Both palms pressed together"),
        ("isl_word_good", "GOOD", SignHandMode.SINGLE_HAND, "Thumb extended upward"),
        ("isl_word_bad", "BAD", SignHandMode.SINGLE_HAND, "Thumb extended downward"),
        ("isl_word_stop", "STOP", SignHandMode.SINGLE_HAND, "Open upright palm"),
    )
    for sid, label, mode, desc in specs:
        registry.register(
            SignDefinition(
                sign_id=sid,
                label=label,
                category=SignCategory.STATIC_WORD,
                hand_mode=mode,
                motion_type=SignMotionType.STATIC,
                description=desc,
                reference_source="ISLRTC Basic Static Signs",
            )
        )


class StaticSignRecognizer:
    """Recognizes static ISL signs with temporal smoothing and unknown rejection."""

    def __init__(
        self,
        min_confidence: float = 0.65,
        smoothing_window: int = 3,
        confirm_count: int = 2,
    ) -> None:
        self.min_confidence = min_confidence
        self.confirm_count = confirm_count
        self.finger_detector = FingerStateDetector()
        self.orientation_detector = OrientationDetector()

        self._single_bundle: Optional[Dict[str, Any]] = None
        self._dual_bundle: Optional[Dict[str, Any]] = None
        self._history: Deque[str] = deque(maxlen=smoothing_window)

    def attach_model(self, bundle: Dict[str, Any], hand_mode: str = "single_hand") -> None:
        """Attach a trained static ISL classifier bundle."""
        if hand_mode == "dual_hand":
            self._dual_bundle = bundle
        else:
            self._single_bundle = bundle

    def reset(self) -> None:
        self._history.clear()
        self.orientation_detector.reset()

    def predict(
        self,
        tracked_frame: TrackedHandsFrame,
        features: Dict[str, Optional[np.ndarray]],
    ) -> Optional[Tuple[str, float]]:
        """Classify static ISL sign, smooth over window, and reject unknowns."""
        if len(tracked_frame.hands) == 0:
            self.reset()
            return None

        raw_label: Optional[str] = None
        raw_conf = 0.0

        # 1. Trained ML bundles if available
        if self._dual_bundle is not None and features.get("dual") is not None:
            raw_label, raw_conf = self._infer_bundle(self._dual_bundle, features["dual"])
        elif self._single_bundle is not None and features.get("single") is not None:
            raw_label, raw_conf = self._infer_bundle(self._single_bundle, features["single"])
        else:
            # 2. Built-in orientation-aware static ISL signs
            raw_label, raw_conf = self._classify_builtin(tracked_frame)

        candidate = (
            raw_label
            if raw_label is not None and raw_conf >= self.min_confidence
            else "unknown"
        )
        self._history.append(candidate)

        top_label, freq = Counter(self._history).most_common(1)[0]
        if top_label == "unknown" or freq < self.confirm_count:
            return None

        return (top_label, round(raw_conf, 3))

    def _classify_builtin(
        self, tracked_frame: TrackedHandsFrame
    ) -> Tuple[Optional[str], float]:
        spatial = self.orientation_detector.analyze_frame(tracked_frame)

        # Dual-hand: NAMASTE (both hands open/upright and palms close together)
        if (
            tracked_frame.left_hand is not None
            and tracked_frame.right_hand is not None
            and spatial.inter_hand_distance is not None
            and spatial.inter_hand_distance <= 0.18
        ):
            fs_l = self.finger_detector.detect_hand(tracked_frame.left_hand)
            fs_r = self.finger_detector.detect_hand(tracked_frame.right_hand)
            ext_l = sum(1 for v in fs_l.fingers.values() if v == FingerState.EXTENDED)
            ext_r = sum(1 for v in fs_r.fingers.values() if v == FingerState.EXTENDED)
            if ext_l >= 4 and ext_r >= 4:
                return "NAMASTE", 0.92

        # Single-hand orientation-aware signs: GOOD (thumb up), BAD (thumb down), STOP (open palm)
        hand = tracked_frame.right_hand or tracked_frame.left_hand
        if hand is not None:
            fs = self.finger_detector.detect_hand(hand)
            ext = {k for k, v in fs.fingers.items() if v == FingerState.EXTENDED}
            fold = {k for k, v in fs.fingers.items() if v == FingerState.FOLDED}
            if ext == {"thumb"} and len(fold) == 4:
                dy = hand.landmarks[4].y - hand.landmarks[2].y
                if dy < -0.04:
                    return "GOOD", 0.85
                if dy > 0.04:
                    return "BAD", 0.85
            if len(ext) == 5:
                return "STOP", 0.84

        return None, 0.0

    @staticmethod
    def _infer_bundle(
        bundle: Dict[str, Any], feat: np.ndarray
    ) -> Tuple[Optional[str], float]:
        est = bundle["estimator"]
        x_in = feat.reshape(1, -1)
        if hasattr(est, "predict_proba"):
            probs = est.predict_proba(x_in)[0]
            pos = int(np.argmax(probs))
            conf = float(probs[pos])
            classes = getattr(est, "classes_", None)
            idx = int(classes[pos]) if classes is not None else pos
        else:
            idx = int(est.predict(x_in)[0])
            conf = 0.75
        return bundle["index_to_label"].get(idx), conf
