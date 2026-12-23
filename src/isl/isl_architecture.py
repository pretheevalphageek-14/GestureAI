"""Core ISL recognition architecture: sign registry, feature extraction, and engine."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Dict, List, Optional, Protocol, Tuple

import numpy as np

from config.settings import ISLConfig
from src.custom_gestures.preprocessing import DatasetPreprocessor, PreprocessingConfig
from src.tracking.landmark_tracker import HandLandmarks, TrackedHandsFrame


class SignCategory(str, Enum):
    """Supported ISL sign categories."""

    ALPHABET = "alphabet"
    NUMBER = "number"
    STATIC_WORD = "static_word"
    DYNAMIC_WORD = "dynamic_word"
    CUSTOM = "custom"


class SignHandMode(str, Enum):
    """Handedness requirement for an ISL sign."""

    SINGLE_HAND = "single_hand"
    DUAL_HAND = "dual_hand"
    EITHER = "either"


class SignMotionType(str, Enum):
    """Temporal nature of an ISL sign."""

    STATIC = "static"
    DYNAMIC = "dynamic"


@dataclass(frozen=True)
class SignDefinition:
    """Metadata describing a supported ISL sign in the registry."""

    sign_id: str
    label: str
    category: SignCategory
    hand_mode: SignHandMode
    motion_type: SignMotionType
    description: str = ""
    reference_source: str = "ISL standard reference"


@dataclass(frozen=True)
class ISLRecognitionResult:
    """Structured output produced by ISLRecognitionEngine."""

    sign_id: Optional[str]
    label: str
    category: Optional[SignCategory]
    motion_type: Optional[SignMotionType]
    hand_mode: Optional[SignHandMode]
    hands_detected: int
    confidence: float
    detected: bool
    is_unknown: bool
    latency_ms: float
    timestamp: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "sign_id": self.sign_id,
            "label": self.label,
            "category": self.category.value if self.category else None,
            "motion_type": self.motion_type.value if self.motion_type else None,
            "hand_mode": self.hand_mode.value if self.hand_mode else None,
            "hands_detected": self.hands_detected,
            "confidence": self.confidence,
            "detected": self.detected,
            "is_unknown": self.is_unknown,
            "latency_ms": self.latency_ms,
            "timestamp": self.timestamp,
        }


class ISLSignRegistry:
    """Central registry of supported ISL signs with duplicate protection."""

    def __init__(self) -> None:
        self._signs: Dict[str, SignDefinition] = {}
        self._label_index: Dict[Tuple[SignCategory, str], str] = {}

    def register(self, sign: SignDefinition) -> SignDefinition:
        """Register a new SignDefinition, rejecting duplicate IDs or labels."""
        clean_id = sign.sign_id.strip()
        clean_label = sign.label.strip()
        if not clean_id or not clean_label:
            raise ValueError("sign_id and label cannot be empty.")
        if clean_id in self._signs:
            raise ValueError(f"Duplicate sign_id: '{clean_id}'.")
        key = (sign.category, clean_label.upper())
        if key in self._label_index:
            raise ValueError(
                f"Duplicate sign label '{clean_label}' in category '{sign.category.value}'."
            )
        self._signs[clean_id] = sign
        self._label_index[key] = clean_id
        return sign

    def get(self, sign_id: str) -> SignDefinition:
        if sign_id not in self._signs:
            raise KeyError(f"Sign '{sign_id}' not found in ISLSignRegistry.")
        return self._signs[sign_id]

    def find_by_label(
        self, label: str, category: Optional[SignCategory] = None
    ) -> Optional[SignDefinition]:
        target = label.strip().upper()
        for sign in self._signs.values():
            if sign.label.upper() == target and (
                category is None or sign.category == category
            ):
                return sign
        return None

    def list_signs(
        self, category: Optional[SignCategory] = None
    ) -> List[SignDefinition]:
        if category is None:
            return list(self._signs.values())
        return [s for s in self._signs.values() if s.category == category]


class ISLFeatureExtractor:
    """Extracts single-hand, dual-hand, and temporal ISL features via Phase 3 preprocessing."""

    def __init__(self, sequence_length: int = 16) -> None:
        self.preprocessor = DatasetPreprocessor(
            PreprocessingConfig(sequence_length=sequence_length)
        )
        self._seq_buffer: Deque[Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = (
            deque(maxlen=sequence_length)
        )

    def reset(self) -> None:
        self._seq_buffer.clear()

    def update_and_extract(
        self, tracked_frame: TrackedHandsFrame
    ) -> Dict[str, Optional[np.ndarray]]:
        """Extract current single-hand, dual-hand, and temporal sequence features."""
        left_arr = self._to_array(tracked_frame.left_hand)
        right_arr = self._to_array(tracked_frame.right_hand)

        if left_arr is None and right_arr is None:
            self._seq_buffer.clear()
            return {"single": None, "dual": None, "sequence_dual": None, "sequence_single": None}

        self._seq_buffer.append((left_arr, right_arr))

        single_feat: Optional[np.ndarray] = None
        active_arr = left_arr if left_arr is not None else right_arr
        if active_arr is not None:
            single_feat = self.preprocessor.extract_frame_features(
                active_arr, None, dual_hand=False
            )

        dual_feat: Optional[np.ndarray] = None
        if left_arr is not None and right_arr is not None:
            dual_feat = self.preprocessor.extract_frame_features(
                left_arr, right_arr, dual_hand=True
            )

        seq_single: Optional[np.ndarray] = None
        seq_dual: Optional[np.ndarray] = None
        if len(self._seq_buffer) >= 4:
            l_list = [
                p[0] if p[0] is not None else np.full((21, 3), np.nan, dtype=np.float32)
                for p in self._seq_buffer
            ]
            r_list = [
                p[1] if p[1] is not None else np.full((21, 3), np.nan, dtype=np.float32)
                for p in self._seq_buffer
            ]
            l_seq = np.stack(l_list, axis=0)
            r_seq = np.stack(r_list, axis=0)
            seq_single = self.preprocessor.featurize_arrays(
                l_seq, r_seq, gesture_type="dynamic", hand_mode="single_hand"
            )
            if left_arr is not None and right_arr is not None:
                seq_dual = self.preprocessor.featurize_arrays(
                    l_seq, r_seq, gesture_type="dynamic", hand_mode="dual_hand"
                )

        return {
            "single": single_feat,
            "dual": dual_feat,
            "sequence_single": seq_single,
            "sequence_dual": seq_dual,
        }

    @staticmethod
    def _to_array(hand: Optional[HandLandmarks]) -> Optional[np.ndarray]:
        if hand is None:
            return None
        return np.array([lm.normalized for lm in hand.landmarks], dtype=np.float32)


class ISLClassifierBackend(Protocol):
    """Pluggable classifier interface for static, dynamic, or dual-hand ISL modules."""

    def predict(
        self,
        tracked_frame: TrackedHandsFrame,
        features: Dict[str, Optional[np.ndarray]],
    ) -> Optional[Tuple[str, float]]:
        """Return (sign_id_or_label, confidence) or None if no prediction."""


class ISLRecognitionEngine:
    """Central ISL coordinator routing landmarks to registered ISL classifiers."""

    def __init__(
        self,
        config: Optional[ISLConfig] = None,
        registry: Optional[ISLSignRegistry] = None,
    ) -> None:
        self.config = config or ISLConfig()
        self.registry = registry or ISLSignRegistry()
        self.feature_extractor = ISLFeatureExtractor(self.config.sequence_length)
        self._classifiers: List[Tuple[str, ISLClassifierBackend]] = []

    def register_classifier(
        self, name: str, classifier: ISLClassifierBackend
    ) -> None:
        """Attach a static, dynamic, alphabet, number, or two-hand classifier."""
        self._classifiers.append((name, classifier))

    def recognize(
        self, tracked_frame: TrackedHandsFrame, timestamp: Optional[float] = None
    ) -> ISLRecognitionResult:
        """Run ISL feature extraction and classification with unknown gating."""
        start = time.perf_counter()
        ts = time.perf_counter() if timestamp is None else timestamp
        hands_count = len(tracked_frame.hands)

        if hands_count == 0:
            self.feature_extractor.reset()
            return self._unknown_result(hands_count, ts, start)

        features = self.feature_extractor.update_and_extract(tracked_frame)
        best_label: Optional[str] = None
        best_conf = 0.0

        for _name, clf in self._classifiers:
            pred = clf.predict(tracked_frame, features)
            if pred is not None:
                lbl, conf = pred
                conf_f = float(conf)
                if conf_f > best_conf:
                    best_conf = conf_f
                if conf_f >= self.config.min_confidence:
                    best_label = lbl
                    best_conf = conf_f
                    break

        if best_label is None or best_conf < self.config.min_confidence:
            return self._unknown_result(hands_count, ts, start, best_conf)

        sign_def = (
            self.registry.find_by_label(best_label)
            or self._try_get_by_id(best_label)
        )
        latency = round((time.perf_counter() - start) * 1000.0, 3)

        return ISLRecognitionResult(
            sign_id=sign_def.sign_id if sign_def else None,
            label=sign_def.label if sign_def else best_label,
            category=sign_def.category if sign_def else None,
            motion_type=sign_def.motion_type if sign_def else None,
            hand_mode=sign_def.hand_mode if sign_def else None,
            hands_detected=hands_count,
            confidence=round(best_conf, 3),
            detected=True,
            is_unknown=False,
            latency_ms=latency,
            timestamp=ts,
        )

    def _try_get_by_id(self, sign_id: str) -> Optional[SignDefinition]:
        try:
            return self.registry.get(sign_id)
        except KeyError:
            return None

    @staticmethod
    def _unknown_result(
        hands_count: int, ts: float, start: float, conf: float = 0.0
    ) -> ISLRecognitionResult:
        return ISLRecognitionResult(
            sign_id=None,
            label="unknown",
            category=None,
            motion_type=None,
            hand_mode=None,
            hands_detected=hands_count,
            confidence=round(conf, 3),
            detected=False,
            is_unknown=True,
            latency_ms=round((time.perf_counter() - start) * 1000.0, 3),
            timestamp=ts,
        )
