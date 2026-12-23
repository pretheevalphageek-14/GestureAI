"""Backend and OpenCV real-time interface for ISL recognition and translation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from config.settings import ISLConfig
from src.isl.alphabet_recognizer import ISLAlphabetRecognizer, register_isl_alphabet
from src.isl.dynamic_sign_recognizer import (
    DynamicSignRecognizer,
    register_isl_dynamic_signs,
)
from src.isl.isl_architecture import ISLRecognitionEngine, ISLRecognitionResult
from src.isl.number_recognizer import ISLNumberRecognizer, register_isl_numbers
from src.isl.sentence_builder import SentenceBuilder
from src.isl.sign_to_text import SignToTextTranslator
from src.isl.static_sign_recognizer import (
    StaticSignRecognizer,
    register_isl_static_signs,
)
from src.isl.tts_engine import ISLTTSController
from src.isl.two_hand_sign_recognizer import (
    TwoHandSignRecognizer,
    register_isl_two_hand_signs,
)
from src.tracking.landmark_tracker import TrackedHandsFrame
from src.vision.visualizer import HandVisualizer


@dataclass(frozen=True)
class TranslationFramePayload:
    """Structured real-time ISL state for OpenCV HUD and future Phase 6 Dashboard."""

    hands_detected: int
    current_sign: str
    confidence: float
    category: Optional[str]
    is_unknown: bool
    recognized_text: str
    sentence_preview: str
    confirmed_sentences: Tuple[str, ...]
    tts_active: bool
    status: str
    latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hands_detected": self.hands_detected,
            "current_sign": self.current_sign,
            "confidence": self.confidence,
            "category": self.category,
            "is_unknown": self.is_unknown,
            "recognized_text": self.recognized_text,
            "sentence_preview": self.sentence_preview,
            "confirmed_sentences": list(self.confirmed_sentences),
            "tts_active": self.tts_active,
            "status": self.status,
            "latency_ms": self.latency_ms,
        }


class ISLTranslationPipeline:
    """Unified real-time ISL recognition, text, sentence, and speech pipeline."""

    def __init__(
        self,
        config: Optional[ISLConfig] = None,
        tts: Optional[ISLTTSController] = None,
        visualizer: Optional[HandVisualizer] = None,
    ) -> None:
        self.config = config or ISLConfig()
        self.engine = ISLRecognitionEngine(self.config)
        self._register_default_vocab()

        self.two_hand = TwoHandSignRecognizer(self.config.min_confidence)
        self.dynamic = DynamicSignRecognizer(self.config.min_confidence)
        self.static = StaticSignRecognizer(self.config.min_confidence)
        self.alphabet = ISLAlphabetRecognizer(self.config.min_confidence)
        self.numbers = ISLNumberRecognizer(self.config.min_confidence)

        # Priority order: two-hand -> dynamic -> static word -> alphabet -> numbers
        self.engine.register_classifier("two_hand", self.two_hand)
        self.engine.register_classifier("dynamic", self.dynamic)
        self.engine.register_classifier("static", self.static)
        self.engine.register_classifier("alphabet", self.alphabet)
        self.engine.register_classifier("numbers", self.numbers)

        self.translator = SignToTextTranslator(self.config.min_confidence)
        self.sentence_builder = SentenceBuilder(self.translator)
        self.tts = tts or ISLTTSController()
        self.visualizer = visualizer or HandVisualizer()

        self.enabled: bool = True
        self.auto_speak_on_confirm: bool = True
        self.last_result: Optional[ISLRecognitionResult] = None

    def _register_default_vocab(self) -> None:
        reg = self.engine.registry
        register_isl_alphabet(reg)
        register_isl_numbers(reg)
        register_isl_static_signs(reg)
        register_isl_dynamic_signs(reg)
        register_isl_two_hand_signs(reg)

    def process_frame(
        self, tracked_frame: TrackedHandsFrame, timestamp: Optional[float] = None
    ) -> TranslationFramePayload:
        """Process one tracked frame through ISL recognition, text, and sentence builder."""
        start = time.perf_counter()
        ts = time.perf_counter() if timestamp is None else timestamp

        if not self.enabled:
            s_state = self.sentence_builder.get_state()
            return TranslationFramePayload(
                hands_detected=len(tracked_frame.hands),
                current_sign="paused",
                confidence=0.0,
                category=None,
                is_unknown=True,
                recognized_text=self.translator.get_text(),
                sentence_preview=s_state.preview,
                confirmed_sentences=s_state.confirmed_sentences,
                tts_active=False,
                status="PAUSED",
                latency_ms=round((time.perf_counter() - start) * 1000.0, 3),
            )

        res = self.engine.recognize(tracked_frame, timestamp=ts)
        self.last_result = res
        buf = self.translator.process(res)
        s_state = self.sentence_builder.update(buf, ts)

        return TranslationFramePayload(
            hands_detected=res.hands_detected,
            current_sign=res.label,
            confidence=res.confidence,
            category=res.category.value if res.category else None,
            is_unknown=res.is_unknown,
            recognized_text=buf.text,
            sentence_preview=s_state.preview,
            confirmed_sentences=s_state.confirmed_sentences,
            tts_active=self.auto_speak_on_confirm,
            status="ACTIVE",
            latency_ms=round((time.perf_counter() - start) * 1000.0, 3),
        )

    def confirm_and_speak(self) -> Optional[str]:
        """Confirm current sentence and optionally speak it via offline TTS."""
        confirmed = self.sentence_builder.confirm_sentence()
        if confirmed and self.auto_speak_on_confirm:
            self.tts.speak(confirmed, is_confirmed=True)
        return confirmed

    def stop_speech(self) -> None:
        self.tts.stop()

    def render_frame(
        self,
        frame_bgr: np.ndarray,
        tracked_frame: TrackedHandsFrame,
        payload: TranslationFramePayload,
        fps: float,
    ) -> np.ndarray:
        """Render webcam landmarks + ISL translation HUD onto frame copy."""
        canvas = self.visualizer.render(
            frame_bgr, tracked_frame, fps=fps, camera_status=f"ISL:{payload.status}"
        )
        h, w = canvas.shape[:2]
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, h - 74), (w, h), (18, 18, 18), -1)
        cv2.addWeighted(overlay, 0.7, canvas, 0.3, 0, canvas)

        sign_line = (
            f"Sign: {payload.current_sign} ({payload.confidence:.0%})  |  "
            f"TTS: {'ON' if payload.tts_active else 'OFF'}  |  "
            f"Latency: {payload.latency_ms:.2f} ms"
        )
        text_line = f"Sentence: {payload.sentence_preview or '(waiting for signs...)'}"

        cv2.putText(
            canvas, sign_line, (12, h - 46),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 235, 255), 1, cv2.LINE_AA
        )
        cv2.putText(
            canvas, text_line, (12, h - 16),
            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 2, cv2.LINE_AA
        )
        return canvas
