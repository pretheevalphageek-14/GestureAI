"""Dynamic ISL sign recognition with motion segmentation, DTW, and temporal ML."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from src.isl.isl_architecture import (
    ISLSignRegistry,
    SignCategory,
    SignDefinition,
    SignHandMode,
    SignMotionType,
)
from src.recognition.dynamic_gesture import DynamicGestureRecognizer
from src.tracking.landmark_tracker import TrackedHandsFrame


def register_isl_dynamic_signs(registry: ISLSignRegistry) -> None:
    """Register baseline dynamic ISL word signs in ISLSignRegistry."""
    specs = (
        ("isl_dyn_hello", "HELLO", SignHandMode.SINGLE_HAND, "Open hand waving side-to-side"),
        ("isl_dyn_thank_you", "THANK_YOU", SignHandMode.SINGLE_HAND, "Hand moving forward/downward"),
        ("isl_dyn_please", "PLEASE", SignHandMode.SINGLE_HAND, "Circular palm motion"),
        ("isl_dyn_come", "COME", SignHandMode.SINGLE_HAND, "Hand beckoning inward"),
    )
    for sid, label, mode, desc in specs:
        registry.register(
            SignDefinition(
                sign_id=sid,
                label=label,
                category=SignCategory.DYNAMIC_WORD,
                hand_mode=mode,
                motion_type=SignMotionType.DYNAMIC,
                description=desc,
                reference_source="ISLRTC Dynamic Word Signs",
            )
        )


def dtw_distance(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    """Compute length-normalized Dynamic Time Warping distance between (T1, D) and (T2, D)."""
    n, m = len(seq_a), len(seq_b)
    if n == 0 or m == 0:
        return float("inf")
    cost = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = float(np.linalg.norm(seq_a[i - 1] - seq_b[j - 1]))
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    return cost[n, m] / float(n + m)


@dataclass(frozen=True)
class DynamicSignSegment:
    """Segmented motion window with start/end timestamps and peak speed."""

    start_ts: float
    end_ts: float
    frame_count: int
    peak_speed: float


class DynamicSignRecognizer:
    """Recognizes dynamic ISL signs via segmentation, DTW templates, and temporal ML."""

    def __init__(
        self,
        min_confidence: float = 0.65,
        start_speed: float = 0.015,
        stop_speed: float = 0.006,
        min_segment_frames: int = 5,
        max_segment_frames: int = 32,
        dtw_max_distance: float = 2.5,
        cooldown_sec: float = 0.7,
    ) -> None:
        self.min_confidence = min_confidence
        self.start_speed = start_speed
        self.stop_speed = stop_speed
        self.min_segment_frames = min_segment_frames
        self.max_segment_frames = max_segment_frames
        self.dtw_max_distance = dtw_max_distance
        self.cooldown_sec = cooldown_sec

        self._dyn_motion = DynamicGestureRecognizer()
        self._ml_single_bundle: Optional[Dict[str, Any]] = None
        self._ml_dual_bundle: Optional[Dict[str, Any]] = None
        self._dtw_templates: Dict[str, List[np.ndarray]] = {}

        self._in_segment: bool = False
        self._segment_frames: Deque[np.ndarray] = deque(maxlen=max_segment_frames)
        self._segment_start_ts: float = 0.0
        self._prev_palm: Optional[Tuple[float, float]] = None
        self._idle_frames: int = 0
        self._peak_speed: float = 0.0
        self._last_trigger_ts: float = -1e9
        self.last_segment: Optional[DynamicSignSegment] = None

    def attach_model(self, bundle: Dict[str, Any], hand_mode: str = "single_hand") -> None:
        """Attach a trained temporal ML bundle (RF/SVM/KNN on resampled sequences)."""
        if hand_mode == "dual_hand":
            self._ml_dual_bundle = bundle
        else:
            self._ml_single_bundle = bundle

    def register_dtw_template(self, label: str, sequence: np.ndarray) -> None:
        """Register a (T, D) normalized trajectory template for DTW matching."""
        if sequence.ndim != 2 or len(sequence) < 2:
            raise ValueError("DTW template must be a 2D (T, D) array with T >= 2.")
        self._dtw_templates.setdefault(label, []).append(sequence.astype(np.float32))

    def reset(self) -> None:
        self._dyn_motion.reset()
        self._in_segment = False
        self._segment_frames.clear()
        self._prev_palm = None
        self._idle_frames = 0
        self._peak_speed = 0.0

    def predict(
        self,
        tracked_frame: TrackedHandsFrame,
        features: Dict[str, Optional[np.ndarray]],
        timestamp: Optional[float] = None,
    ) -> Optional[Tuple[str, float]]:
        """Segment motion and classify dynamic ISL signs."""
        ts = 0.0 if timestamp is None else timestamp
        if len(tracked_frame.hands) == 0:
            self.reset()
            return None

        if (ts - self._last_trigger_ts) < self.cooldown_sec:
            return None

        # 1. Update motion segmentation state
        hand = tracked_frame.right_hand or tracked_frame.left_hand
        palm_xy = (
            sum(hand.landmarks[i].x for i in (0, 1, 5, 9, 13, 17)) / 6.0,
            sum(hand.landmarks[i].y for i in (0, 1, 5, 9, 13, 17)) / 6.0,
        )
        speed = (
            math.hypot(palm_xy[0] - self._prev_palm[0], palm_xy[1] - self._prev_palm[1])
            if self._prev_palm is not None
            else 0.0
        )
        self._prev_palm = palm_xy

        feat_vec = features.get("dual") if features.get("dual") is not None else features.get("single")
        if speed >= self.start_speed and not self._in_segment:
            self._in_segment = True
            self._segment_start_ts = ts
            self._segment_frames.clear()
            self._idle_frames = 0
            self._peak_speed = speed

        if self._in_segment and feat_vec is not None:
            self._segment_frames.append(feat_vec)
            self._peak_speed = max(self._peak_speed, speed)
            if speed < self.stop_speed:
                self._idle_frames += 1
            else:
                self._idle_frames = 0

            # Segment completed on stop hold or max length
            if (
                self._idle_frames >= 2
                or len(self._segment_frames) >= self.max_segment_frames
            ):
                seg_len = len(self._segment_frames)
                self._in_segment = False
                if seg_len >= self.min_segment_frames:
                    self.last_segment = DynamicSignSegment(
                        self._segment_start_ts, ts, seg_len, round(self._peak_speed, 4)
                    )
                    if self._dtw_templates:
                        dtw_res = self._match_dtw(np.stack(list(self._segment_frames), axis=0))
                        if dtw_res is not None:
                            self._last_trigger_ts = ts
                            return dtw_res

        # 2. Temporal ML bundle on sliding-window sequence
        if self._ml_dual_bundle is not None and features.get("sequence_dual") is not None:
            lbl, conf = self._infer_bundle(self._ml_dual_bundle, features["sequence_dual"])
            if lbl and conf >= self.min_confidence:
                self._last_trigger_ts = ts
                return (lbl, round(conf, 3))

        if self._ml_single_bundle is not None and features.get("sequence_single") is not None:
            lbl, conf = self._infer_bundle(self._ml_single_bundle, features["sequence_single"])
            if lbl and conf >= self.min_confidence:
                self._last_trigger_ts = ts
                return (lbl, round(conf, 3))

        # 3. Baseline dynamic trajectory mapping (wave -> HELLO, circle -> PLEASE, etc.)
        dyn_res = self._dyn_motion.update_frame(tracked_frame, ts)
        for side in ("Right", "Left"):
            dr = dyn_res.get(side)
            if dr is not None and dr.completed and dr.confidence >= self.min_confidence:
                mapped = {
                    "wave": "HELLO",
                    "circular_clockwise": "PLEASE",
                    "circular_anticlockwise": "PLEASE",
                    "swipe_down": "THANK_YOU",
                    "hand_approaching": "COME",
                }.get(dr.gesture)
                if mapped:
                    self._last_trigger_ts = ts
                    return (mapped, dr.confidence)

        return None

    def _match_dtw(self, seq: np.ndarray) -> Optional[Tuple[str, float]]:
        best_label: Optional[str] = None
        best_dist = float("inf")
        for label, templates in self._dtw_templates.items():
            for tmpl in templates:
                dist = dtw_distance(seq, tmpl)
                if dist < best_dist:
                    best_dist = dist
                    best_label = label

        if best_label is None or best_dist > self.dtw_max_distance:
            return None
        conf = max(0.0, min(0.95, 1.0 - (best_dist / self.dtw_max_distance) * 0.45))
        if conf < self.min_confidence:
            return None
        return (best_label, round(conf, 3))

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
