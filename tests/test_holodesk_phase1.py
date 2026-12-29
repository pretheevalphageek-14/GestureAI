"""Phase 1 tests for Holo Desk real-time dual-hand tracking and /ws/hands."""

from __future__ import annotations

import asyncio
import unittest

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.api.server import create_app
from src.dashboard.app_state import CommandCenterService
from src.tracking.landmark_tracker import HandLandmarks, LandmarkPoint, TrackedHandsFrame


def _make_hand(handedness: str, pinch: bool = False) -> HandLandmarks:
    pts = [
        LandmarkPoint(i, 0.5, 0.5, 0.0, 640, 360) for i in range(21)
    ]
    pts[0] = LandmarkPoint(0, 0.5, 0.6, 0.0, 640, 432)
    pts[9] = LandmarkPoint(9, 0.5, 0.4, 0.0, 640, 288)
    pts[4] = LandmarkPoint(4, 0.48, 0.30, 0.0, 614, 216)
    pts[8] = (
        LandmarkPoint(8, 0.485, 0.305, 0.0, 620, 220)
        if pinch
        else LandmarkPoint(8, 0.65, 0.25, -0.02, 832, 180)
    )
    return HandLandmarks(
        hand_index=0 if handedness == "Left" else 1,
        handedness=handedness,
        confidence=0.94,
        landmarks=tuple(pts),
    )


class TestHoloDeskPhase1(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = CommandCenterService()

    def test_zero_one_two_hands_pinch_and_normalization(self) -> None:
        # Zero hands
        s0 = self.svc.publish_hands_frame(
            TrackedHandsFrame(hands=()),
            timestamp=100.0,
            tracking_status="NO_HANDS",
            frame_width=1280,
            frame_height=720,
        )
        self.assertEqual(s0["sequence"], 1)
        self.assertEqual(s0["tracking_status"], "NO_HANDS")
        self.assertIsNone(s0["left_hand"])
        self.assertIsNone(s0["right_hand"])

        # One hand with out-of-range landmark clamped to [0, 1] and pinch=True
        right = _make_hand("Right", pinch=True)
        s1 = self.svc.publish_hands_frame(
            TrackedHandsFrame(hands=(right,)),
            timestamp=101.0,
            tracking_status="TRACKING",
            frame_width=1280,
            frame_height=720,
            right_gesture="pinch",
        )
        self.assertEqual(s1["sequence"], 2)
        self.assertIsNone(s1["left_hand"])
        self.assertIsNotNone(s1["right_hand"])
        self.assertTrue(s1["right_hand"]["pinch"])
        for lm in s1["right_hand"]["landmarks"]:
            self.assertGreaterEqual(lm["x"], 0.0)
            self.assertLessEqual(lm["x"], 1.0)
            self.assertGreaterEqual(lm["y"], 0.0)
            self.assertLessEqual(lm["y"], 1.0)

        # Two hands
        left = _make_hand("Left", pinch=False)
        s2 = self.svc.publish_hands_frame(
            TrackedHandsFrame(hands=(left, right)),
            timestamp=102.0,
            tracking_status="TRACKING",
            frame_width=1280,
            frame_height=720,
            left_gesture="pointing",
            right_gesture="pinch",
        )
        self.assertEqual(s2["sequence"], 3)
        self.assertEqual(len(s2["hands"]), 2)
        self.assertFalse(s2["left_hand"]["pinch"])
        self.assertTrue(s2["right_hand"]["pinch"])

    def test_bounded_latest_state_queue_drops_stale_frames(self) -> None:
        loop = asyncio.new_event_loop()
        try:
            q: asyncio.Queue = asyncio.Queue(maxsize=1)
            self.svc._push_latest_nonblocking(q, {"sequence": 1})
            self.svc._push_latest_nonblocking(q, {"sequence": 2})
            self.svc._push_latest_nonblocking(q, {"sequence": 3})
            self.assertEqual(q.qsize(), 1)
            self.assertEqual(q.get_nowait()["sequence"], 3)
        finally:
            loop.close()

    def test_holo_desk_disables_os_mouse_and_preserves_estop(self) -> None:
        self.svc.set_active_mode("holo_desk")
        self.assertFalse(self.svc.gesture_os.cursor_control_enabled)
        self.svc.gesture_os.safety.trigger_emergency_stop("test_estop")
        snap = self.svc.publish_hands_frame(
            TrackedHandsFrame(hands=()),
            timestamp=103.0,
            tracking_status="NO_HANDS",
            frame_width=1280,
            frame_height=720,
        )
        self.assertTrue(snap["emergency_stopped"])

    def test_ws_hands_auth_and_stream(self) -> None:
        app = create_app(self.svc)
        token = app.state.auth.token
        client = TestClient(app)

        with self.assertRaises(WebSocketDisconnect) as ctx:
            with client.websocket_connect("/ws/hands?token=invalid"):
                pass
        self.assertEqual(ctx.exception.code, 1008)

        with client.websocket_connect(f"/ws/hands?token={token}") as ws:
            msg = ws.receive_json()
            self.assertIn("sequence", msg)
            self.assertIn("tracking_status", msg)
            self.assertIn("hands", msg)
