"""Two-hand ISL sign recognition preserving Left/Right identity and spatial sync."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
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


def register_isl_two_hand_signs(registry: ISLSignRegistry) -> None:
    """Register baseline two-hand ISL signs in ISLSignRegistry."""
    specs = (
        ("isl_2h_together", "TOGETHER", SignMotionType.DYNAMIC, "Both hands approaching and meeting"),
        ("isl_2h_help", "HELP", SignMotionType.STATIC, "Fist resting on open palm"),
        ("isl_2h_book", "BOOK", SignMotionType.STATIC, "Both open palms side-by-side"),
        ("isl_2h_different", "DIFFERENT", SignMotionType.DYNAMIC, "Both index fingers separating"),
    )
    for sid, label, m_type, desc in specs:
        registry.register(
            SignDefinition(
                sign_id=sid,
                label=label,
                category=(
                    SignCategory.DYNAMIC_WORD
                    if m_type == SignMotionType.DYNAMIC
                    else SignCategory.STATIC_WORD
                ),
                hand_mode=SignHandMode.DUAL_HAND,
                motion_type=m_type,
                description=desc,
                reference_source="ISLRTC Two-Hand Signs",
            )
        )


@dataclass(frozen=True)
class TwoHandSignResult:
    """Detailed two-hand ISL spatial and recognition result."""

    label: str
    confidence: float
    detected: bool
    inter_hand_distance: Optional[float]
    synchronized_motion: bool


class TwoHandSignRecognizer:
    """Recognizes static and dynamic two-hand ISL signs requiring both hands."""

    def __init__(self, min_confidence: float = 0.65, sync_window: int = 6) -> None:
        self.min_confidence = min_confidence
        self.finger_detector = FingerStateDetector()
        self.orientation_detector = OrientationDetector()

        self._dual_static_bundle: Optional[Dict[str, Any]] = None
        self._dual_dynamic_bundle: Optional[Dict[str, Any]] = None
        self._dist_history: Deque[float] = deque(maxlen=sync_window)
        self._vel_history: Deque[Tuple[Tuple[float, float], Tuple[float, float]]] = (
            deque(maxlen=sync_window)
        )
        self._prev_centers: Optional[
            Tuple[Tuple[float, float], Tuple[float, float]]
        ] = None

    def attach_model(self, bundle: Dict[str, Any], motion_type: str = "static") -> None:
        if motion_type == "dynamic":
            self._dual_dynamic_bundle = bundle
        else:
            self._dual_static_bundle = bundle

    def reset(self) -> None:
        self._dist_history.clear()
        self._vel_history.clear()
        self._prev_centers = None
        self.orientation_detector.reset()

    def predict(
        self,
        tracked_frame: TrackedHandsFrame,
        features: Dict[str, Optional[np.ndarray]],
    ) -> Optional[Tuple[str, float]]:
        """ISLClassifierBackend-compatible prediction; returns None if < 2 hands."""
        res = self.recognize(tracked_frame, features)
        if not res.detected:
            return None
        return (res.label, res.confidence)

    def recognize(
        self,
        tracked_frame: TrackedHandsFrame,
        features: Dict[str, Optional[np.ndarray]],
    ) -> TwoHandSignResult:
        """Evaluate two-hand ISL signs; never invents a sign with 1 hand."""
        if tracked_frame.left_hand is None or tracked_frame.right_hand is None:
            self.reset()
            return TwoHandSignResult("unknown", 0.0, False, None, False)

        spatial = self.orientation_detector.analyze_frame(tracked_frame)
        dist = spatial.inter_hand_distance
        if dist is not None:
            self._dist_history.append(dist)

        l_xy = spatial.left_hand.palm_center[:2]
        r_xy = spatial.right_hand.palm_center[:2]
        sync = False
        if self._prev_centers is not None:
            lv = (l_xy[0] - self._prev_centers[0][0], l_xy[1] - self._prev_centers[0][1])
            rv = (r_xy[0] - self._prev_centers[1][0], r_xy[1] - self._prev_centers[1][1])
            self._vel_history.append((lv, rv))
            ls = math.hypot(*lv)
            rs = math.hypot(*rv)
            if ls > 0.005 and rs > 0.005:
                dot = (lv[0] * rv[0] + lv[1] * rv[1]) / (ls * rs)
                sync = abs(dot) >= 0.70
        self._prev_centers = (l_xy, r_xy)

        # 1. Trained dual-hand dynamic/static ML models
        if (
            self._dual_dynamic_bundle is not None
            and features.get("sequence_dual") is not None
        ):
            lbl, conf = self._infer_bundle(
                self._dual_dynamic_bundle, features["sequence_dual"]
            )
            if lbl and conf >= self.min_confidence:
                return TwoHandSignResult(lbl, round(conf, 3), True, dist, sync)

        if self._dual_static_bundle is not None and features.get("dual") is not None:
            lbl, conf = self._infer_bundle(self._dual_static_bundle, features["dual"])
            if lbl and conf >= self.min_confidence:
                return TwoHandSignResult(lbl, round(conf, 3), True, dist, sync)

        # 2. Geometric & spatial two-hand ISL rules
        fs_l = self.finger_detector.detect_hand(tracked_frame.left_hand)
        fs_r = self.finger_detector.detect_hand(tracked_frame.right_hand)
        ext_l = {k for k, v in fs_l.fingers.items() if v == FingerState.EXTENDED}
        ext_r = {k for k, v in fs_r.fingers.items() if v == FingerState.EXTENDED}
        fold_l = {k for k, v in fs_l.fingers.items() if v == FingerState.FOLDED}
        fold_r = {k for k, v in fs_r.fingers.items() if v == FingerState.FOLDED}

        # TOGETHER: hands approaching and meeting close together
        if (
            len(self._dist_history) >= 3
            and (self._dist_history[0] - self._dist_history[-1]) >= 0.08
            and (dist is not None and dist <= 0.22)
        ):
            return TwoHandSignResult("TOGETHER", 0.85, True, dist, sync)

        # DIFFERENT: both index fingers extended and separating
        if (
            ext_l == {"index"}
            and ext_r == {"index"}
            and len(self._dist_history) >= 3
            and (self._dist_history[-1] - self._dist_history[0]) >= 0.08
        ):
            return TwoHandSignResult("DIFFERENT", 0.84, True, dist, sync)

        # HELP: one closed fist + one open palm close together
        if dist is not None and dist <= 0.30:
            if (len(fold_l) == 5 and len(ext_r) >= 4) or (
                len(fold_r) == 5 and len(ext_l) >= 4
            ):
                return TwoHandSignResult("HELP", 0.83, True, dist, sync)

        # BOOK: both open palms side-by-side at moderate close distance
        if dist is not None and 0.18 < dist <= 0.42 and len(ext_l) == 5 and len(ext_r) == 5:
            return TwoHandSignResult("BOOK", 0.82, True, dist, sync)

        return TwoHandSignResult("unknown", 0.0, False, dist, sync)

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
