"""Offline voice, clap wake-up, and command modules for GestureAI Holo Desk."""

from src.voice.clap_detector import ClapDetector, ClapDetectorConfig
from src.voice.command_parser import VoiceActionType, VoiceCommandIntent, parse_voice_command
from src.voice.vosk_assistant import VoskAssistantConfig, VoskVoiceAssistant

__all__ = [
    "ClapDetector",
    "ClapDetectorConfig",
    "VoiceActionType",
    "VoiceCommandIntent",
    "VoskAssistantConfig",
    "VoskVoiceAssistant",
    "parse_voice_command",
]
