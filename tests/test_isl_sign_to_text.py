"""Unit tests for ISL Sign-to-Text Translation."""

import unittest

from src.isl import (
    ISLRecognitionResult,
    SignCategory,
    SignHandMode,
    SignMotionType,
    SignToTextTranslator,
)


def _res(label: str, cat: SignCategory, ts: float, conf: float = 0.9) -> ISLRecognitionResult:
    return ISLRecognitionResult(
        sign_id=f"id_{label}",
        label=label,
        category=cat,
        motion_type=SignMotionType.STATIC,
        hand_mode=SignHandMode.SINGLE_HAND,
        hands_detected=1,
        confidence=conf,
        detected=True,
        is_unknown=False,
        latency_ms=0.1,
        timestamp=ts,
    )


class TestSignToTextTranslator(unittest.TestCase):
    """Tests for letter/number/word buffering, duplicate suppression, and editing."""

    def test_letters_numbers_words_and_correction(self) -> None:
        tr = SignToTextTranslator(confirm_frames=2, duplicate_cooldown_sec=0.8)

        # Fingerspell "HI" then word "NAMASTE" then number "5"
        tr.process(_res("H", SignCategory.ALPHABET, 0.1))
        s1 = tr.process(_res("H", SignCategory.ALPHABET, 0.2))
        self.assertTrue(s1.appended)

        # Duplicate within cooldown suppressed
        tr.process(_res("H", SignCategory.ALPHABET, 0.3))
        s_dup = tr.process(_res("H", SignCategory.ALPHABET, 0.4))
        self.assertFalse(s_dup.appended)

        tr.process(_res("I", SignCategory.ALPHABET, 0.5))
        tr.process(_res("I", SignCategory.ALPHABET, 0.6))
        tr.insert_space()
        tr.process(_res("NAMASTE", SignCategory.STATIC_WORD, 1.0))
        tr.process(_res("NAMASTE", SignCategory.STATIC_WORD, 1.1))
        tr.process(_res("5", SignCategory.NUMBER, 1.5))
        tr.process(_res("5", SignCategory.NUMBER, 1.6))

        self.assertEqual(tr.get_text(), "HI NAMASTE 5")

        tr.backspace()
        self.assertEqual(tr.get_text(), "HI NAMASTE")
        tr.clear()
        self.assertEqual(tr.get_text(), "")


if __name__ == "__main__":
    unittest.main()
