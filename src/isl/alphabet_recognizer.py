"""ISL Alphabet Recognition (A-Z) with single-hand geometry and dual-hand ML support.

Verified Reference & Coverage Note:
    In Indian Sign Language (ISLRTC standard fingerspelling), most alphabet
    signs (18 of 26) are two-handed static configurations, 6 (C, I, L, O, U, V)
    are single-handed static configurations, and J/Z involve dynamic motion.
    - Built-in geometric rules cover the single-hand static subset (C, I, L, O, U, V)
      for both Left and Right hands.
    - Two-hand and dynamic letters require a trained ISL model (loaded via
      `attach_static_model` / `attach_dynamic_model`) from Modules 10-11.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.isl.isl_architecture import (
    ISLSignRegistry,
    SignCategory,
    SignDefinition,
    SignHandMode,
    SignMotionType,
)
from src.recognition.finger_detector import (
    FINGER_NAMES,
    FingerState,
    FingerStateDetector,
)
from src.tracking.landmark_tracker import HandLandmarks, TrackedHandsFrame

SINGLE_HAND_STATIC_LETTERS = ("C", "I", "L", "O", "U", "V")
DYNAMIC_LETTERS = ("J", "Z")
DUAL_HAND_STATIC_LETTERS = (
    "A", "B", "D", "E", "F", "G", "H", "K", "M",
    "N", "P", "Q", "R", "S", "T", "W", "X", "Y",
)


def register_isl_alphabet(registry: ISLSignRegistry) -> None:
    """Populate ISLSignRegistry with A-Z definitions and accurate hand/motion modes."""
    for letter in SINGLE_HAND_STATIC_LETTERS:
        registry.register(
            SignDefinition(
                sign_id=f"isl_alpha_{letter.lower()}",
                label=letter,
                category=SignCategory.ALPHABET,
                hand_mode=SignHandMode.SINGLE_HAND,
                motion_type=SignMotionType.STATIC,
                description=f"ISL single-hand static letter '{letter}'",
                reference_source="ISLRTC Standard ISL Fingerspelling",
            )
        )
    for letter in DUAL_HAND_STATIC_LETTERS:
        registry.register(
            SignDefinition(
                sign_id=f"isl_alpha_{letter.lower()}",
                label=letter,
                category=SignCategory.ALPHABET,
                hand_mode=SignHandMode.DUAL_HAND,
                motion_type=SignMotionType.STATIC,
                description=f"ISL two-hand static letter '{letter}'",
                reference_source="ISLRTC Standard ISL Fingerspelling",
            )
        )
    for letter in DYNAMIC_LETTERS:
        registry.register(
            SignDefinition(
                sign_id=f"isl_alpha_{letter.lower()}",
                label=letter,
                category=SignCategory.ALPHABET,
                hand_mode=SignHandMode.SINGLE_HAND,
                motion_type=SignMotionType.DYNAMIC,
                description=f"ISL dynamic motion letter '{letter}'",
                reference_source="ISLRTC Standard ISL Fingerspelling",
            )
        )


@dataclass(frozen=True)
class AlphabetPrediction:
    """Structured output for ISL alphabet recognition."""

    letter: str
    confidence: float
    detected: bool
    is_duplicate_suppressed: bool
    hand_mode: str


class ISLAlphabetRecognizer:
    """Hybrid ISL A-Z recognizer (single-hand geometry + pluggable dual-hand ML)."""

    def __init__(
        self,
        min_confidence: float = 0.65,
        duplicate_cooldown_sec: float = 1.0,
    ) -> None:
        self.min_confidence = min_confidence
        self.duplicate_cooldown_sec = duplicate_cooldown_sec
        self.finger_detector = FingerStateDetector()

        self._dual_static_bundle: Optional[Dict[str, Any]] = None
        self._single_static_bundle: Optional[Dict[str, Any]] = None
        self._last_letter: Optional[str] = None
        self._last_emit_ts: float = -1e9

    def attach_static_model(
        self, bundle: Dict[str, Any], hand_mode: str = "dual_hand"
    ) -> None:
        """Attach a trained scikit-learn bundle for full A-Z static coverage."""
        if hand_mode == "dual_hand":
            self._dual_static_bundle = bundle
        else:
            self._single_static_bundle = bundle

    def reset_duplicate_state(self) -> None:
        self._last_letter = None
        self._last_emit_ts = -1e9

    def predict(
        self,
        tracked_frame: TrackedHandsFrame,
        features: Dict[str, Optional[np.ndarray]],
        timestamp: float = 0.0,
    ) -> Optional[Tuple[str, float]]:
        """ISLClassifierBackend-compatible prediction returning (letter, confidence)."""
        res = self.recognize(tracked_frame, features, timestamp=timestamp)
        if not res.detected or res.is_duplicate_suppressed:
            return None
        return (res.letter, res.confidence)

    def recognize(
        self,
        tracked_frame: TrackedHandsFrame,
        features: Dict[str, Optional[np.ndarray]],
        timestamp: float = 0.0,
    ) -> AlphabetPrediction:
        """Recognize an ISL alphabet sign with duplicate suppression."""
        if len(tracked_frame.hands) == 0:
            self.reset_duplicate_state()
            return AlphabetPrediction("unknown", 0.0, False, False, "none")

        letter: Optional[str] = None
        conf = 0.0
        mode = "single_hand"

        # 1. Two-hand static ML model (covers 18 two-hand ISL letters when trained)
        if (
            self._dual_static_bundle is not None
            and features.get("dual") is not None
        ):
            letter, conf = self._infer_bundle(
                self._dual_static_bundle, features["dual"]
            )
            mode = "dual_hand"

        # 2. Single-hand static ML model (if attached)
        elif (
            self._single_static_bundle is not None
            and features.get("single") is not None
        ):
            letter, conf = self._infer_bundle(
                self._single_static_bundle, features["single"]
            )
            mode = "single_hand"

        # 3. Built-in geometric single-hand rules for C, I, L, O, U, V
        else:
            hand = tracked_frame.right_hand or tracked_frame.left_hand
            if hand is not None:
                letter, conf = self._classify_single_hand_geometry(hand)
                mode = "single_hand"

        if letter is None or conf < self.min_confidence:
            return AlphabetPrediction("unknown", round(conf, 3), False, False, mode)

        # Duplicate suppression for repeated identical letters
        suppressed = False
        if (
            letter == self._last_letter
            and (timestamp - self._last_emit_ts) < self.duplicate_cooldown_sec
        ):
            suppressed = True
        else:
            self._last_letter = letter
            self._last_emit_ts = timestamp

        return AlphabetPrediction(
            letter=letter,
            confidence=round(conf, 3),
            detected=True,
            is_duplicate_suppressed=suppressed,
            hand_mode=mode,
        )

    def _classify_single_hand_geometry(
        self, hand: HandLandmarks
    ) -> Tuple[Optional[str], float]:
        fs = self.finger_detector.detect_hand(hand)
        f = fs.fingers
        lms = hand.landmarks
        palm_scale = max(
            math.hypot(lms[9].x - lms[0].x, lms[9].y - lms[0].y), 1e-6
        )
        base_conf = sum(fs.confidences[n] for n in FINGER_NAMES) / 5.0

        ext = {n for n in FINGER_NAMES if f[n] == FingerState.EXTENDED}
        fold = {n for n in FINGER_NAMES if f[n] == FingerState.FOLDED}
        part = {n for n in FINGER_NAMES if f[n] == FingerState.PARTIALLY_EXTENDED}

        thumb_idx_ratio = (
            math.hypot(lms[4].x - lms[8].x, lms[4].y - lms[8].y) / palm_scale
        )
        idx_mid_gap = (
            math.hypot(lms[8].x - lms[12].x, lms[8].y - lms[12].y) / palm_scale
        )

        # 'O': thumb tip touches index tip, remaining fingers curled/partial
        if thumb_idx_ratio <= 0.30 and {"ring", "pinky"}.issubset(fold | part):
            return "O", round(min(0.92, 0.5 * base_conf + 0.45), 3)

        # 'L': thumb + index extended, middle/ring/pinky folded
        if ext == {"thumb", "index"} and {"middle", "ring", "pinky"}.issubset(fold):
            return "L", round(min(0.93, 0.5 * base_conf + 0.45), 3)

        # 'I': only pinky extended
        if ext == {"pinky"} and {"index", "middle", "ring"}.issubset(fold):
            return "I", round(min(0.92, 0.5 * base_conf + 0.44), 3)

        # 'U' vs 'V': index + middle extended, ring + pinky folded
        if {"index", "middle"}.issubset(ext) and {"ring", "pinky"}.issubset(fold):
            if idx_mid_gap >= 0.32:
                return "V", round(min(0.92, 0.5 * base_conf + 0.44), 3)
            return "U", round(min(0.90, 0.5 * base_conf + 0.42), 3)

        # 'C': curved partial fingers with open thumb-index arc
        if len(part) >= 2 and 0.35 < thumb_idx_ratio < 0.95 and len(fold) <= 1:
            return "C", round(min(0.85, 0.5 * base_conf + 0.35), 3)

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
