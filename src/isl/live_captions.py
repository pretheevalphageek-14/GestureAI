"""Live ISL Captions controller extending SentenceBuilder, SignToText, and TTS."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.isl.sentence_builder import SentenceBuilder
from src.isl.sign_to_text import SignToTextTranslator
from src.isl.tts_engine import ISLTTSController

DEFAULT_SUGGESTION_VOCAB = (
    "HELLO",
    "HELP",
    "HOW",
    "HOME",
    "THANK",
    "THANKS",
    "PLEASE",
    "WATER",
    "FOOD",
    "YES",
    "NO",
    "GOOD",
    "MORNING",
    "NIGHT",
    "NAME",
    "SORRY",
    "WELCOME",
    "STOP",
    "START",
    "SIGN",
)


class LiveCaptionsController:
    """Builds live editable captions from stabilized ISL sign predictions."""

    def __init__(
        self,
        translator: Optional[SignToTextTranslator] = None,
        sentence_builder: Optional[SentenceBuilder] = None,
        tts: Optional[ISLTTSController] = None,
        min_confidence: float = 0.65,
        duplicate_cooldown_sec: float = 1.4,
    ) -> None:
        self.translator = translator or SignToTextTranslator()
        self.sentence_builder = sentence_builder or SentenceBuilder(self.translator)
        self.tts = tts or ISLTTSController()
        self.min_confidence = min_confidence
        self.duplicate_cooldown_sec = duplicate_cooldown_sec

        self.paused: bool = False
        self.text_buffer: str = ""
        self.prediction_history: List[Dict[str, Any]] = []
        self._last_label: Optional[str] = None
        self._last_accepted_ts: float = -10.0

    def set_paused(self, paused: bool) -> None:
        self.paused = bool(paused)

    def clear(self) -> None:
        self.text_buffer = ""
        self.sentence_builder.clear_all()
        self._last_label = None

    def set_text(self, text: str) -> None:
        """Allow manual user editing of the caption buffer."""
        self.text_buffer = text

    def ingest_prediction(
        self,
        label: str,
        confidence: float,
        timestamp: float,
        category: str = "alphabet",
    ) -> Dict[str, Any]:
        """Accept a recognized sign, suppressing duplicates and unknown signs."""
        clean = label.strip()
        if self.paused:
            return self.get_state()

        if not clean or clean.lower() in ("none", "unknown") or confidence < self.min_confidence:
            self.prediction_history.append(
                {
                    "label": "UNKNOWN",
                    "confidence": round(float(confidence), 3),
                    "accepted": False,
                    "timestamp": timestamp,
                }
            )
            self.prediction_history = self.prediction_history[-25:]
            return self.get_state()

        # Prevent repeated letters when user holds the same sign
        if (
            self._last_label == clean
            and (timestamp - self._last_accepted_ts) < self.duplicate_cooldown_sec
        ):
            return self.get_state()

        self._last_label = clean
        self._last_accepted_ts = timestamp
        if len(clean) == 1 and clean.isalpha():
            self.text_buffer += clean.upper()
        else:
            if self.text_buffer and not self.text_buffer.endswith(" "):
                self.text_buffer += " "
            self.text_buffer += clean + " "

        self.prediction_history.append(
            {
                "label": clean,
                "confidence": round(float(confidence), 3),
                "accepted": True,
                "timestamp": timestamp,
            }
        )
        self.prediction_history = self.prediction_history[-25:]
        return self.get_state()

    def get_suggestions(self, limit: int = 5) -> List[str]:
        """Return prefix-matched local word suggestions for the current partial token."""
        if not self.text_buffer.strip():
            return []
        last_token = self.text_buffer.split(" ")[-1].upper()
        if not last_token:
            return []
        return [w for w in DEFAULT_SUGGESTION_VOCAB if w.startswith(last_token)][:limit]

    def apply_suggestion(self, word: str) -> str:
        parts = self.text_buffer.split(" ")
        parts[-1] = word.upper()
        self.text_buffer = " ".join(parts) + " "
        return self.text_buffer

    def speak(self) -> bool:
        clean = self.text_buffer.strip()
        if not clean:
            return False
        return self.tts.speak_confirmed_text(clean)

    def get_state(self) -> Dict[str, Any]:
        return {
            "paused": self.paused,
            "text": self.text_buffer,
            "suggestions": self.get_suggestions(),
            "prediction_history": list(self.prediction_history[-10:]),
            "min_confidence": self.min_confidence,
            "scope_note": "Supports recognized static letters/signs from loaded models; not continuous ISL grammar translation.",
        }
