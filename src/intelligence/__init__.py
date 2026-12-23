"""Phase 7 Advanced Intelligence package for GestureAI."""

from src.intelligence.adaptive_learning import AdaptiveLearningEngine, AdaptiveProfileState
from src.intelligence.automation_engine import (
    ALLOWED_AUTOMATION_ACTIONS,
    AutomationEvent,
    AutomationRule,
    GestureAutomationEngine,
)
from src.intelligence.gesture_intelligence import (
    ConflictResolution,
    GestureConflict,
    GestureIntelligenceConfig,
    GestureIntelligenceEngine,
    IntelligentGestureOutput,
)
from src.intelligence.performance_optimizer import (
    BenchmarkResult,
    benchmark_dict,
    normalize_landmarks_fast,
    run_intelligence_benchmark,
)
from src.intelligence.prediction_optimizer import OptimizedPredictionEngine, OptimizerConfig
from src.intelligence.two_hand_intelligence import (
    TwoHandIntelligenceEngine,
    TwoHandIntelligenceResult,
)

__all__ = [
    "ALLOWED_AUTOMATION_ACTIONS",
    "AdaptiveLearningEngine",
    "AdaptiveProfileState",
    "AutomationEvent",
    "AutomationRule",
    "BenchmarkResult",
    "ConflictResolution",
    "GestureAutomationEngine",
    "GestureConflict",
    "GestureIntelligenceConfig",
    "GestureIntelligenceEngine",
    "IntelligentGestureOutput",
    "OptimizedPredictionEngine",
    "OptimizerConfig",
    "TwoHandIntelligenceEngine",
    "TwoHandIntelligenceResult",
    "benchmark_dict",
    "normalize_landmarks_fast",
    "run_intelligence_benchmark",
]
