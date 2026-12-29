"""Phase 4 tests for Holo Desk offline Vosk voice assistant and command parser."""

from __future__ import annotations

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.server import create_app
from src.dashboard.app_state import CommandCenterService
from src.isl.tts_engine import ISLTTSController, NullTTSBackend
from src.voice.command_parser import VoiceActionType, parse_voice_command
from src.voice.vosk_assistant import VoskAssistantConfig, VoskVoiceAssistant


class TestHoloDeskPhase4(unittest.TestCase):
    def test_command_parser_valid_and_invalid(self) -> None:
        self.assertEqual(
            parse_voice_command("Open cameras in Istanbul").action,
            VoiceActionType.OPEN_CAMERA,
        )
        self.assertEqual(
            parse_voice_command("Open cameras in Istanbul").target,
            "istanbul",
        )
        self.assertEqual(
            parse_voice_command("open cameras in helsinki").target,
            "helsinki",
        )
        self.assertEqual(
            parse_voice_command("open cameras in tokyo").target,
            "tokyo",
        )
        self.assertEqual(
            parse_voice_command("Show globe").action,
            VoiceActionType.SHOW_GLOBE,
        )
        self.assertEqual(
            parse_voice_command("Close all").action,
            VoiceActionType.CLOSE_ALL,
        )
        # Arbitrary shell or unclear speech rejected
        self.assertEqual(
            parse_voice_command("rm -rf / && calc.exe").action,
            VoiceActionType.UNKNOWN,
        )
        self.assertEqual(
            parse_voice_command("   ").action,
            VoiceActionType.UNKNOWN,
        )

    def test_sleeping_state_cooldown_and_tts(self) -> None:
        spoken = []
        tts = ISLTTSController(backend=NullTTSBackend())
        orig_speak = tts.speak
        tts.speak = lambda text, is_confirmed=True: (spoken.append(text) or orig_speak(text, is_confirmed=is_confirmed))

        awake = [False]
        va = VoskVoiceAssistant(
            tts=tts,
            is_awake_fn=lambda: awake[0],
            config=VoskAssistantConfig(
                model_path=Path("nonexistent_vosk_dir"),
                command_cooldown_sec=1.5,
                duplicate_window_sec=2.5,
            ),
        )

        # Missing model fails gracefully
        self.assertFalse(va.load_model())
        self.assertIsNotNone(va.last_error)

        # Ignores commands while asleep
        res_asleep = va.process_transcript("Show globe", timestamp=1.0)
        self.assertFalse(res_asleep["executed"])
        self.assertEqual(res_asleep["reason"], "holodesk_asleep")

        # Awake: executes valid command & speaks response
        awake[0] = True
        res_ok = va.process_transcript("Show globe", timestamp=2.0)
        self.assertTrue(res_ok["executed"])
        self.assertEqual(len(spoken), 1)

        # Cooldown blocks immediate repeat
        res_cd = va.process_transcript("Close all", timestamp=2.5)
        self.assertFalse(res_cd["executed"])
        self.assertEqual(res_cd["reason"], "cooldown")

        # Duplicate suppression within duplicate_window_sec
        res_dup = va.process_transcript("Show globe", timestamp=4.0)
        self.assertFalse(res_dup["executed"])
        self.assertEqual(res_dup["reason"], "duplicate_suppressed")

    def test_voice_api_endpoints(self) -> None:
        svc = CommandCenterService()
        app = create_app(svc)
        token = app.state.auth.token
        client = TestClient(app, headers={"Authorization": f"Bearer {token}"})

        # Asleep -> ignored
        r1 = client.post("/api/holodesk/voice/command", json={"transcript": "Show globe"})
        self.assertEqual(r1.status_code, 200)
        self.assertFalse(r1.json()["executed"])

        # Wake -> force awake -> executes
        client.post("/api/holodesk/wake")
        svc.holo_state = "awake"
        r2 = client.post("/api/holodesk/voice/command", json={"transcript": "Open cameras in Tokyo"})
        self.assertTrue(r2.json()["executed"])
        self.assertEqual(r2.json()["target"], "tokyo")
