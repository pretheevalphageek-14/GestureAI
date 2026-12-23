"""Word segmentation and sentence construction from confirmed ISL sign tokens."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from src.isl.sign_to_text import SignToTextTranslator, TextBufferSnapshot


@dataclass(frozen=True)
class SentenceState:
    """Preview and confirmed sentence state with explicit scope metadata."""

    preview: str
    confirmed_sentences: Tuple[str, ...]
    word_count: int
    translation_scope: str = "confirmed_sign_gloss_sequence"


class SentenceBuilder:
    """Builds editable sentences from confirmed ISL tokens with pause segmentation."""

    def __init__(
        self,
        translator: Optional[SignToTextTranslator] = None,
        pause_space_sec: float = 1.8,
    ) -> None:
        self.translator = translator or SignToTextTranslator()
        self.pause_space_sec = pause_space_sec
        self.confirmed_sentences: List[str] = []
        self._last_activity_ts: Optional[float] = None

    def update(self, snapshot: TextBufferSnapshot, timestamp: float) -> SentenceState:
        """Segment words on signing pauses and return current sentence preview."""
        if snapshot.appended:
            self._last_activity_ts = timestamp
        elif (
            self._last_activity_ts is not None
            and (timestamp - self._last_activity_ts) >= self.pause_space_sec
            and snapshot.tokens
        ):
            self.translator.insert_space()
            self._last_activity_ts = None

        return self.get_state()

    def confirm_sentence(self) -> Optional[str]:
        """Finalize the current preview into confirmed_sentences and clear buffer."""
        preview = self.format_sentence(self.translator.get_text())
        if not preview:
            return None
        self.confirmed_sentences.append(preview)
        self.translator.clear()
        self._last_activity_ts = None
        return preview

    def edit_last_sentence(self, new_text: str) -> None:
        """Manually correct the most recently confirmed sentence."""
        if self.confirmed_sentences and new_text.strip():
            self.confirmed_sentences[-1] = new_text.strip()

    def clear_all(self) -> None:
        self.translator.clear()
        self.confirmed_sentences.clear()
        self._last_activity_ts = None

    def get_state(self) -> SentenceState:
        raw = self.translator.get_text()
        preview = self.format_sentence(raw)
        words = [w for w in raw.split(" ") if w]
        return SentenceState(
            preview=preview,
            confirmed_sentences=tuple(self.confirmed_sentences),
            word_count=len(words),
        )

    @staticmethod
    def format_sentence(text: str) -> str:
        """Capitalize first letter without inventing or guessing missing words."""
        clean = " ".join(text.strip().split())
        if not clean:
            return ""
        return clean[0].upper() + clean[1:]
