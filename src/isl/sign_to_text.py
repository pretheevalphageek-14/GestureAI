"""Sign-to-Text translation buffer for ISL letters, numbers, and word signs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from src.isl.isl_architecture import ISLRecognitionResult, SignCategory


@dataclass(frozen=True)
class TextBufferSnapshot:
    """Immutable snapshot of the current Sign-to-Text translation state."""

    text: str
    tokens: tuple[str, ...]
    last_label: Optional[str]
    last_confidence: float
    appended: bool


class SignToTextTranslator:
    """Converts ISLRecognitionResult stream into a clean, editable text buffer."""

    def __init__(
        self,
        min_confidence: float = 0.65,
        confirm_frames: int = 2,
        duplicate_cooldown_sec: float = 1.0,
    ) -> None:
        self.min_confidence = min_confidence
        self.confirm_frames = confirm_frames
        self.duplicate_cooldown_sec = duplicate_cooldown_sec

        self._tokens: List[str] = []
        self._last_token_is_char_stream: bool = False
        self._pending_label: Optional[str] = None
        self._pending_count: int = 0
        self._last_committed_label: Optional[str] = None
        self._last_committed_ts: float = -1e9
        self._last_confidence: float = 0.0

    def process(self, result: ISLRecognitionResult) -> TextBufferSnapshot:
        """Process one ISLRecognitionResult and update text buffer if confirmed."""
        if (
            not result.detected
            or result.is_unknown
            or result.confidence < self.min_confidence
        ):
            self._pending_label = None
            self._pending_count = 0
            return self.snapshot(appended=False)

        if result.label == self._pending_label:
            self._pending_count += 1
        else:
            self._pending_label = result.label
            self._pending_count = 1

        if self._pending_count < self.confirm_frames:
            return self.snapshot(appended=False)

        # Duplicate suppression
        if (
            result.label == self._last_committed_label
            and (result.timestamp - self._last_committed_ts)
            < self.duplicate_cooldown_sec
        ):
            return self.snapshot(appended=False)

        self._append_result(result)
        self._last_committed_label = result.label
        self._last_committed_ts = result.timestamp
        self._last_confidence = result.confidence
        self._pending_count = 0
        return self.snapshot(appended=True)

    def _append_result(self, result: ISLRecognitionResult) -> None:
        """Append letters/numbers into current token; append word signs as whole words."""
        is_char = result.category in (SignCategory.ALPHABET, SignCategory.NUMBER)
        if is_char:
            if self._tokens and self._tokens[-1] != " " and self._last_token_is_char_stream:
                self._tokens[-1] = self._tokens[-1] + result.label
            else:
                self._tokens.append(result.label)
            self._last_token_is_char_stream = True
        else:
            self._tokens.append(result.label)
            self._last_token_is_char_stream = False

    def insert_space(self) -> None:
        if self._tokens and self._tokens[-1] != " ":
            self._tokens.append(" ")
            self._last_token_is_char_stream = False

    def append_token(self, label: str, is_char: bool = True) -> None:
        """Explicitly append a confirmed letter/number or word token to the buffer."""
        clean = label.strip()
        if not clean or clean in ("none", "unknown", "paused"):
            return
        if is_char:
            if self._tokens and self._tokens[-1] != " " and self._last_token_is_char_stream:
                self._tokens[-1] = self._tokens[-1] + clean
            else:
                self._tokens.append(clean)
            self._last_token_is_char_stream = True
        else:
            self._tokens.append(clean)
            self._last_token_is_char_stream = False

    def backspace(self) -> None:
        """Delete last character of a fingerspelled token, or remove last word token."""
        if not self._tokens:
            return
        last = self._tokens[-1]
        if last == " " or len(last) <= 1 or not self._last_token_is_char_stream:
            self._tokens.pop()
            self._last_token_is_char_stream = False
        else:
            self._tokens[-1] = last[:-1]

    def clear(self) -> None:
        """Clear all text and reset confirmation state."""
        self._tokens.clear()
        self._last_token_is_char_stream = False
        self._pending_label = None
        self._pending_count = 0
        self._last_committed_label = None
        self._last_committed_ts = -1e9
        self._last_confidence = 0.0

    def get_text(self) -> str:
        """Render current tokens into a clean space-separated string."""
        parts = [t for t in self._tokens if t != " "]
        return " ".join(parts)

    def snapshot(self, appended: bool = False) -> TextBufferSnapshot:
        return TextBufferSnapshot(
            text=self.get_text(),
            tokens=tuple(self._tokens),
            last_label=self._last_committed_label,
            last_confidence=self._last_confidence,
            appended=appended,
        )
