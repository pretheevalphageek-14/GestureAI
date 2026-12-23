"""Unit tests for ISL Text-to-Speech Engine."""

import unittest
from typing import List, Optional, Tuple

from src.isl import ISLTTSController, TTSConfig


class _MockTTSBackend:
    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.spoken: List[Tuple[str, int, Optional[str]]] = []
        self.stopped = 0

    def speak(self, text: str, rate: int, voice: Optional[str]) -> bool:
        if self.should_fail:
            raise RuntimeError("Audio device unavailable")
        self.spoken.append((text, rate, voice))
        return True

    def stop(self) -> None:
        self.stopped += 1


class TestISLTTSController(unittest.TestCase):
    """Tests for confirmed-only speech, rate/voice config, stop, and failure safety."""

    def test_confirmed_only_speech_rate_voice_and_stop(self) -> None:
        backend = _MockTTSBackend()
        tts = ISLTTSController(TTSConfig(rate_wpm=180), backend=backend)

        # Unconfirmed intermediate text is NOT spoken
        self.assertFalse(tts.speak("HI", is_confirmed=False))
        self.assertEqual(backend.spoken, [])

        tts.set_rate(200)
        tts.set_voice("Microsoft Zira Desktop")
        self.assertTrue(tts.speak("Namaste", is_confirmed=True))
        self.assertEqual(backend.spoken, [("Namaste", 200, "Microsoft Zira Desktop")])

        tts.stop()
        self.assertEqual(backend.stopped, 1)

    def test_speech_engine_failure_handled_safely(self) -> None:
        tts = ISLTTSController(backend=_MockTTSBackend(should_fail=True))
        self.assertFalse(tts.speak("Hello", is_confirmed=True))


if __name__ == "__main__":
    unittest.main()
