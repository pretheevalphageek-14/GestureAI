"""Unit tests for the Intelligent Finger Counting module."""

import unittest
from typing import Iterable

from config.settings import FingerCountingConfig
from src.recognition import (
    FINGER_NAMES,
    FingerCounter,
    FingerState,
    HandFingerStates,
)


def _make_hand_states(
    hand: str,
    extended: Iterable[str] = (),
    partial: Iterable[str] = (),
    conf: float = 0.9,
) -> HandFingerStates:
    ext_set = set(extended)
    part_set = set(partial)
    fingers = {}
    confs = {}
    for name in FINGER_NAMES:
        if name in ext_set:
            fingers[name] = FingerState.EXTENDED
        elif name in part_set:
            fingers[name] = FingerState.PARTIALLY_EXTENDED
        else:
            fingers[name] = FingerState.FOLDED
        confs[name] = conf
    return HandFingerStates(hand=hand, hand_index=0, fingers=fingers, confidences=confs)


class TestFingerCounter(unittest.TestCase):
    """Tests for dual-hand finger counting, missing hands, and smoothing."""

    def test_dual_hand_combined_counting_0_to_10(self) -> None:
        counter = FingerCounter(FingerCountingConfig(smoothing_window=1))
        left = _make_hand_states("Left", extended=("thumb", "index", "middle"))
        right = _make_hand_states("Right", extended=("index", "middle", "ring", "pinky"))

        result = counter.count_frame([left, right])
        self.assertEqual(result.hands_detected, 2)
        self.assertIsNotNone(result.left_hand)
        self.assertIsNotNone(result.right_hand)
        self.assertEqual(result.left_hand.count, 3)
        self.assertEqual(result.right_hand.count, 4)
        self.assertEqual(result.combined_count, 7)

        all_ten = counter.count_frame(
            [
                _make_hand_states("Left", extended=FINGER_NAMES),
                _make_hand_states("Right", extended=FINGER_NAMES),
            ]
        )
        self.assertEqual(all_ten.combined_count, 10)

    def test_missing_hand_is_none_not_closed_fist(self) -> None:
        counter = FingerCounter(FingerCountingConfig(smoothing_window=1))
        only_left = _make_hand_states("Left", extended=("index", "middle"))

        result = counter.count_frame([only_left])
        self.assertEqual(result.hands_detected, 1)
        self.assertIsNotNone(result.left_hand)
        self.assertEqual(result.left_hand.count, 2)
        self.assertIsNone(result.right_hand)
        self.assertEqual(result.combined_count, 2)

        no_hands = counter.count_frame([])
        self.assertEqual(no_hands.hands_detected, 0)
        self.assertIsNone(no_hands.left_hand)
        self.assertIsNone(no_hands.right_hand)
        self.assertEqual(no_hands.combined_count, 0)

    def test_partial_finger_policies(self) -> None:
        hand = _make_hand_states("Left", extended=("index",), partial=("middle", "ring"))

        exclude_counter = FingerCounter(
            FingerCountingConfig(partial_finger_policy="exclude", smoothing_window=1)
        )
        self.assertEqual(exclude_counter.count_frame([hand]).left_hand.count, 1)

        include_counter = FingerCounter(
            FingerCountingConfig(partial_finger_policy="include", smoothing_window=1)
        )
        self.assertEqual(include_counter.count_frame([hand]).left_hand.count, 3)

    def test_deduplicates_same_handedness_in_frame(self) -> None:
        counter = FingerCounter(FingerCountingConfig(smoothing_window=1))
        low_conf = _make_hand_states("Left", extended=("index",), conf=0.6)
        high_conf = _make_hand_states("Left", extended=("index", "middle", "ring"), conf=0.95)

        result = counter.count_frame([low_conf, high_conf])
        self.assertEqual(result.hands_detected, 1)
        self.assertEqual(result.left_hand.count, 3)
        self.assertEqual(result.combined_count, 3)

    def test_smoothing_stabilizes_single_frame_glitch(self) -> None:
        counter = FingerCounter(FingerCountingConfig(smoothing_window=3))
        three = _make_hand_states("Right", extended=("index", "middle", "ring"))
        two_glitch = _make_hand_states("Right", extended=("index", "middle"))

        self.assertEqual(counter.count_frame([three]).right_hand.count, 3)
        self.assertEqual(counter.count_frame([three]).right_hand.count, 3)
        # Single-frame drop to 2 is smoothed out by majority vote [3, 3, 2] -> 3
        self.assertEqual(counter.count_frame([two_glitch]).right_hand.count, 3)


if __name__ == "__main__":
    unittest.main()
