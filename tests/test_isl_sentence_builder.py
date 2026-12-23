"""Unit tests for ISL Word and Sentence Construction."""

import unittest

from src.isl import SentenceBuilder, SignCategory, SignToTextTranslator
from tests.test_isl_sign_to_text import _res


class TestSentenceBuilder(unittest.TestCase):
    """Tests for pause-based segmentation, sentence confirmation, and editing."""

    def test_pause_segmentation_and_sentence_confirmation(self) -> None:
        tr = SignToTextTranslator(confirm_frames=1, duplicate_cooldown_sec=0.2)
        sb = SentenceBuilder(tr, pause_space_sec=1.5)

        sb.update(tr.process(_res("H", SignCategory.ALPHABET, 0.1)), 0.1)
        sb.update(tr.process(_res("I", SignCategory.ALPHABET, 0.4)), 0.4)

        # Pause >= 1.5s inserts word boundary space automatically
        sb.update(tr.snapshot(appended=False), 2.1)
        sb.update(tr.process(_res("NAMASTE", SignCategory.STATIC_WORD, 2.2)), 2.2)

        state = sb.get_state()
        self.assertEqual(state.preview, "HI NAMASTE")
        self.assertEqual(state.word_count, 2)

        confirmed = sb.confirm_sentence()
        self.assertEqual(confirmed, "HI NAMASTE")
        self.assertEqual(sb.get_state().preview, "")
        self.assertEqual(sb.confirmed_sentences, ["HI NAMASTE"])


if __name__ == "__main__":
    unittest.main()
