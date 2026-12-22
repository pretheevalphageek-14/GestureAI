"""GestureAI Phase 2 intelligent recognition modules."""

from src.recognition.dynamic_gesture import (
    DynamicGestureRecognizer,
    DynamicGestureResult,
    TrajectorySample,
)
from src.recognition.finger_counter import (
    DualHandFingerCount,
    FingerCounter,
    HandFingerCount,
)
from src.recognition.finger_detector import (
    FINGER_NAMES,
    FingerState,
    FingerStateDetector,
    HandFingerStates,
)
from src.recognition.gesture_classifier import (
    HandGestureSummary,
    UnifiedGestureClassifier,
    UnifiedGestureOutput,
)
from src.recognition.orientation_detector import (
    DualHandSpatialAnalysis,
    HandOrientation,
    OrientationDetector,
    PalmFacing,
)
from src.recognition.prediction_smoother import (
    GestureEvent,
    PredictionSmoother,
    StabilizedGestureOutput,
)
from src.recognition.static_gesture import (
    CustomGestureRule,
    StaticGestureRecognizer,
    StaticGestureResult,
)
from src.recognition.two_hand_gesture import (
    CombinedGestureResult,
    CustomCombinedRule,
    TwoHandGestureRecognizer,
)

__all__ = [
    "FINGER_NAMES",
    "FingerState",
    "FingerStateDetector",
    "HandFingerStates",
    "FingerCounter",
    "HandFingerCount",
    "DualHandFingerCount",
    "PalmFacing",
    "HandOrientation",
    "DualHandSpatialAnalysis",
    "OrientationDetector",
    "CustomGestureRule",
    "StaticGestureRecognizer",
    "StaticGestureResult",
    "DynamicGestureRecognizer",
    "DynamicGestureResult",
    "TrajectorySample",
    "CombinedGestureResult",
    "CustomCombinedRule",
    "TwoHandGestureRecognizer",
    "HandGestureSummary",
    "UnifiedGestureClassifier",
    "UnifiedGestureOutput",
    "GestureEvent",
    "PredictionSmoother",
    "StabilizedGestureOutput",
]
