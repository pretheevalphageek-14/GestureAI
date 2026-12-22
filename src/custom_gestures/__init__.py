"""Phase 3 Custom Gesture Studio package."""

from src.custom_gestures.action_manager import (
    ActionAssignment,
    ActionExecutionResult,
    ActionManager,
    ActionSecurityError,
    ActionType,
)
from src.custom_gestures.custom_recognizer import (
    CustomGestureRecognizer,
    CustomPrediction,
    CustomRecognitionFrame,
)
from src.custom_gestures.dataset_collector import (
    DatasetCollector,
    DatasetError,
    DatasetSampleRecord,
    DuplicateSampleError,
    InvalidSampleError,
)
from src.custom_gestures.dataset_labeler import (
    AnnotationEvent,
    DatasetLabeler,
    DatasetStatistics,
)
from src.custom_gestures.gesture_manager import (
    CustomGestureDefinition,
    CustomGestureManager,
    DuplicateGestureError,
    GestureCategory,
    GestureManagementError,
    GestureNotFoundError,
    HandednessRequirement,
    TrainingStatus,
)
from src.custom_gestures.gesture_recorder import (
    GestureRecorder,
    RecordedFrame,
    RecordedSample,
    RecordingConfig,
    RecordingStatus,
)
from src.custom_gestures.model_evaluator import (
    ClassMetrics,
    EvaluationReport,
    ModelEvaluator,
    SplitMetrics,
)
from src.custom_gestures.model_registry import (
    MODEL_COMPATIBILITY_TAG,
    ModelRecord,
    ModelRegistry,
    ModelRegistryError,
)
from src.custom_gestures.model_trainer import (
    CustomModelTrainer,
    TrainedModelArtifact,
    TrainingAlgorithm,
    TrainingConfig,
    TrainingError,
)
from src.custom_gestures.preprocessing import (
    DatasetPreprocessor,
    DatasetSplit,
    PreprocessingConfig,
)

__all__ = [
    "GestureCategory",
    "HandednessRequirement",
    "TrainingStatus",
    "GestureManagementError",
    "DuplicateGestureError",
    "GestureNotFoundError",
    "CustomGestureDefinition",
    "CustomGestureManager",
    "RecordingStatus",
    "RecordedFrame",
    "RecordedSample",
    "RecordingConfig",
    "GestureRecorder",
    "DatasetError",
    "InvalidSampleError",
    "DuplicateSampleError",
    "DatasetSampleRecord",
    "DatasetCollector",
    "AnnotationEvent",
    "DatasetStatistics",
    "DatasetLabeler",
    "PreprocessingConfig",
    "DatasetSplit",
    "DatasetPreprocessor",
    "TrainingAlgorithm",
    "TrainingError",
    "TrainingConfig",
    "TrainedModelArtifact",
    "CustomModelTrainer",
    "ClassMetrics",
    "SplitMetrics",
    "EvaluationReport",
    "ModelEvaluator",
    "MODEL_COMPATIBILITY_TAG",
    "ModelRegistryError",
    "ModelRecord",
    "ModelRegistry",
    "CustomPrediction",
    "CustomRecognitionFrame",
    "CustomGestureRecognizer",
    "ActionType",
    "ActionSecurityError",
    "ActionAssignment",
    "ActionExecutionResult",
    "ActionManager",
]
