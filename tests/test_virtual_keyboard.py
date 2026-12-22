"""Unit tests for the Virtual Keyboard module."""

import unittest
from typing import List, Tuple

from src.gesture_os import VirtualKeyboard, VirtualKeyboardConfig


class _MockKeyboardBackend:
    def __init__(self) -> None:
        self.taps: List[Tuple[str, Tuple[str, ...]]] = []

    def tap_key(self, key: str, modifiers: Tuple[str, ...] = ()) -> None:
        self.taps.append((key, modifiers))

    def press_combo(self, keys: Tuple[str, ...]) -> None:
        if keys:
            self.taps.append((keys[-1], keys[:-1]))


class TestVirtualKeyboard(unittest.TestCase):
    """Tests for key selection, modifiers, Space/Enter/Backspace, and anti-repeat."""

    def test_hover_selection_modifiers_and_cooldown(self) -> None:
        backend = _MockKeyboardBackend()
        kb = VirtualKeyboard(
            VirtualKeyboardConfig(key_cooldown_sec=0.3, dwell_confirm_sec=0.5),
            backend=backend,
        )
        kb.open()

        # Select SHIFT (row 2, col 0) and confirm
        self.assertEqual(kb.confirm_key("SHIFT", 1.0), "MOD:SHIFT")
        self.assertIn("SHIFT", kb.active_modifiers)

        # Within cooldown -> prevented
        self.assertIsNone(kb.confirm_key("A", 1.1))

        # After cooldown -> types 'a' with SHIFT modifier, then clears modifier
        self.assertEqual(kb.confirm_key("A", 1.5), "A")
        self.assertEqual(backend.taps[-1], ("a", ("SHIFT",)))
        self.assertEqual(len(kb.active_modifiers), 0)

        # Special keys Space, Enter, Backspace
        kb.confirm_key("SPACE", 2.0)
        kb.confirm_key("BACKSPACE", 2.5)
        kb.confirm_key("ENTER", 3.0)
        self.assertEqual(
            [t[0] for t in backend.taps[-3:]], ["SPACE", "BACKSPACE", "ENTER"]
        )


if __name__ == "__main__":
    unittest.main()
