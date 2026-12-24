"""Phase 5 Indian Sign Language (ISL) recognition and translation package."""

from src.isl.alphabet_recognizer import (
    DUAL_HAND_STATIC_LETTERS,
    DYNAMIC_LETTERS,
    SINGLE_HAND_STATIC_LETTERS,
    AlphabetPrediction,
    ISLAlphabetRecognizer,
    register_isl_alphabet,
)
from src.isl.dynamic_sign_recognizer import (
    DynamicSignRecognizer,
    DynamicSignSegment,
    dtw_distance,
    register_isl_dynamic_signs,
)
from src.isl.isl_architecture import (
    ISLClassifierBackend,
    ISLFeatureExtractor,
    ISLRecognitionEngine,
    ISLRecognitionResult,
    ISLSignRegistry,
    SignCategory,
    SignDefinition,
    SignHandMode,
    SignMotionType,
)
from src.isl.isl_dataset import ISLDatasetManager
from src.isl.isl_evaluator import (
    ISLEvaluationSummary,
    ISLEvaluator,
    LiveWebcamEvalMetrics,
)
from src.isl.isl_trainer import ISLModelTrainer, ISLTrainingResult
from src.isl.number_recognizer import (
    ISLNumberRecognizer,
    NumberPrediction,
    register_isl_numbers,
)
from src.isl.sentence_builder import SentenceBuilder, SentenceState
from src.isl.sign_to_text import SignToTextTranslator, TextBufferSnapshot
from src.isl.static_sign_recognizer import (
    StaticSignRecognizer,
    register_isl_static_signs,
)
from src.isl.sanket_adapter import SanketHolisticAdapter, normalize_sanket_sequence
from src.isl.sanket_inference import SanketISLInferenceEngine, SanketPrediction
from src.isl.sanket_model import (
    SanketModelBundle,
    SanketModelLoader,
    SanketModelLoadError,
    SignTransformer,
)
from src.isl.translation_interface import (
    ISLTranslationPipeline,
    TranslationFramePayload,
)
from src.isl.tts_engine import (
    ISLTTSController,
    NullTTSBackend,
    TTSBackend,
    TTSConfig,
    WindowsSAPIBackend,
)
from src.isl.two_hand_sign_recognizer import (
    TwoHandSignRecognizer,
    TwoHandSignResult,
    register_isl_two_hand_signs,
)

__all__ = [
    "SignCategory",
    "SignHandMode",
    "SignMotionType",
    "SignDefinition",
    "ISLRecognitionResult",
    "ISLSignRegistry",
    "ISLFeatureExtractor",
    "ISLClassifierBackend",
    "ISLRecognitionEngine",
    "SINGLE_HAND_STATIC_LETTERS",
    "DUAL_HAND_STATIC_LETTERS",
    "DYNAMIC_LETTERS",
    "AlphabetPrediction",
    "register_isl_alphabet",
    "ISLAlphabetRecognizer",
    "NumberPrediction",
    "register_isl_numbers",
    "ISLNumberRecognizer",
    "register_isl_static_signs",
    "StaticSignRecognizer",
    "dtw_distance",
    "DynamicSignSegment",
    "register_isl_dynamic_signs",
    "DynamicSignRecognizer",
    "TwoHandSignResult",
    "register_isl_two_hand_signs",
    "TwoHandSignRecognizer",
    "TextBufferSnapshot",
    "SignToTextTranslator",
    "SentenceState",
    "SentenceBuilder",
    "TTSBackend",
    "WindowsSAPIBackend",
    "NullTTSBackend",
    "TTSConfig",
    "ISLTTSController",
    "ISLDatasetManager",
    "ISLTrainingResult",
    "ISLModelTrainer",
    "TranslationFramePayload",
    "ISLTranslationPipeline",
    "LiveWebcamEvalMetrics",
    "ISLEvaluationSummary",
    "ISLEvaluator",
]
