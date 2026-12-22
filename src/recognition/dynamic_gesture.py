"""Temporal dynamic gesture recognition engine for both hands."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from config.settings import DynamicGestureConfig
from src.tracking.landmark_tracker import HandLandmarks, TrackedHandsFrame

_PALM_IDS = (0, 1, 5, 9, 13, 17)
_WRIST_ID = 0
_THUMB_TIP_ID = 4
_INDEX_TIP_ID = 8
_MIDDLE_MCP_ID = 9


@dataclass(frozen=True)
class TrajectorySample:
    """Single smoothed temporal observation for one hand."""

    timestamp: float
    x: float
    y: float
    palm_scale: float
    pinch_ratio: float


@dataclass(frozen=True)
class DynamicGestureResult:
    """Dynamic gesture recognition result for a single hand."""

    hand: str
    gesture: str
    detected: bool
    completed: bool
    confidence: float
    duration_sec: float
    velocity: Tuple[float, float, float]
    acceleration: Tuple[float, float]
    direction: str

    def to_dict(self) -> Dict[str, object]:
        """Serialize dynamic gesture result."""
        return {
            "hand": self.hand,
            "gesture": self.gesture,
            "detected": self.detected,
            "completed": self.completed,
            "confidence": self.confidence,
            "duration_sec": self.duration_sec,
            "velocity": self.velocity,
            "acceleration": self.acceleration,
            "direction": self.direction,
        }


@dataclass
class _HandTemporalState:
    """Mutable per-hand trajectory buffer and cooldown state."""

    samples: Deque[TrajectorySample] = field(default_factory=deque)
    missing_frames: int = 0
    cooldown_until: float = 0.0
    was_pinching: bool = False
    pinch_start_time: Optional[float] = None
    had_recent_motion: bool = False
    prev_velocity: Tuple[float, float] = (0.0, 0.0)


class DynamicGestureRecognizer:
    """Recognizes directional, continuous, and interaction gestures over time."""

    def __init__(self, config: Optional[DynamicGestureConfig] = None) -> None:
        """Initialize per-hand temporal buffers and gesture thresholds."""
        self.config = config or DynamicGestureConfig()
        self._states: Dict[str, _HandTemporalState] = {
            "Left": _HandTemporalState(samples=deque(maxlen=self.config.window_size)),
            "Right": _HandTemporalState(samples=deque(maxlen=self.config.window_size)),
        }

    def update_frame(
        self, tracked_frame: TrackedHandsFrame, timestamp: float
    ) -> Dict[str, Optional[DynamicGestureResult]]:
        """Update temporal histories and evaluate dynamic gestures for both hands."""
        results: Dict[str, Optional[DynamicGestureResult]] = {
            "Left": None,
            "Right": None,
        }
        observed = {"Left": tracked_frame.left_hand, "Right": tracked_frame.right_hand}

        for side, hand in observed.items():
            if hand is None:
                self._handle_missing(side)
                continue
            results[side] = self._update_hand(side, hand, timestamp)

        return results

    def reset(self) -> None:
        """Reset all temporal trajectories and cooldowns."""
        for state in self._states.values():
            state.samples.clear()
            state.missing_frames = 0
            state.cooldown_until = 0.0
            state.was_pinching = False
            state.pinch_start_time = None
            state.had_recent_motion = False
            state.prev_velocity = (0.0, 0.0)

    def _handle_missing(self, side: str) -> None:
        state = self._states[side]
        state.missing_frames += 1
        if state.missing_frames > self.config.max_missing_frames:
            state.samples.clear()
            state.was_pinching = False
            state.pinch_start_time = None
            state.had_recent_motion = False
            state.prev_velocity = (0.0, 0.0)

    def _update_hand(
        self, side: str, hand: HandLandmarks, timestamp: float
    ) -> DynamicGestureResult:
        state = self._states[side]
        state.missing_frames = 0
        raw_x, raw_y, raw_scale, pinch_ratio = self._extract_metrics(hand)

        # Exponential moving average smoothing to suppress single-frame jitter
        if state.samples:
            prev = state.samples[-1]
            a = self.config.smoothing_alpha
            sx = a * raw_x + (1.0 - a) * prev.x
            sy = a * raw_y + (1.0 - a) * prev.y
            s_scale = a * raw_scale + (1.0 - a) * prev.palm_scale
        else:
            sx, sy, s_scale = raw_x, raw_y, raw_scale

        sample = TrajectorySample(timestamp, sx, sy, s_scale, pinch_ratio)
        state.samples.append(sample)

        vx, vy, v_scale, ax, ay = self._compute_kinematics(state)
        direction = self._direction_label(vx, vy)

        # Single-frame or insufficient history can never trigger a completed gesture
        if len(state.samples) < self.config.min_samples:
            return self._empty_result(side, (vx, vy, v_scale), (ax, ay), direction)

        # Check pinch-and-release interaction gesture
        pinch_res = self._check_pinch_and_release(
            side, state, sample, (vx, vy, v_scale), (ax, ay), direction
        )
        if pinch_res is not None:
            return pinch_res

        if timestamp < state.cooldown_until:
            return self._empty_result(side, (vx, vy, v_scale), (ax, ay), direction)

        # Evaluate trajectory gestures
        candidate = (
            self._check_wave(side, state, (vx, vy, v_scale), (ax, ay), direction)
            or self._check_circular(side, state, (vx, vy, v_scale), (ax, ay), direction)
            or self._check_swipe(side, state, (vx, vy, v_scale), (ax, ay), direction)
            or self._check_depth_motion(side, state, (vx, vy, v_scale), (ax, ay), direction)
            or self._check_move_and_hold(side, state, (vx, vy, v_scale), (ax, ay), direction)
        )

        if candidate is not None:
            state.cooldown_until = timestamp + self.config.cooldown_sec
            if candidate.gesture.startswith("swipe") or candidate.gesture in (
                "wave",
                "circular_clockwise",
                "circular_anticlockwise",
            ):
                state.samples.clear()
                state.samples.append(sample)
                state.had_recent_motion = True
            return candidate

        if math.hypot(vx, vy) >= self.config.swipe_min_velocity * 0.5:
            state.had_recent_motion = True

        return self._empty_result(side, (vx, vy, v_scale), (ax, ay), direction)

    def _check_pinch_and_release(
        self,
        side: str,
        state: _HandTemporalState,
        sample: TrajectorySample,
        vel: Tuple[float, float, float],
        acc: Tuple[float, float],
        direction: str,
    ) -> Optional[DynamicGestureResult]:
        is_pinching = sample.pinch_ratio <= self.config.pinch_threshold
        if is_pinching and not state.was_pinching:
            state.was_pinching = True
            state.pinch_start_time = sample.timestamp
            return None

        if not is_pinching and state.was_pinching:
            start_t = state.pinch_start_time or sample.timestamp
            duration = max(0.0, sample.timestamp - start_t)
            state.was_pinching = False
            state.pinch_start_time = None
            if sample.timestamp >= state.cooldown_until and duration >= 0.05:
                state.cooldown_until = sample.timestamp + self.config.cooldown_sec
                return DynamicGestureResult(
                    hand=side,
                    gesture="pinch_and_release",
                    detected=True,
                    completed=True,
                    confidence=0.86,
                    duration_sec=round(duration, 3),
                    velocity=vel,
                    acceleration=acc,
                    direction=direction,
                )
        return None

    def _check_swipe(
        self,
        side: str,
        state: _HandTemporalState,
        vel: Tuple[float, float, float],
        acc: Tuple[float, float],
        direction: str,
    ) -> Optional[DynamicGestureResult]:
        pts = list(state.samples)
        dt = pts[-1].timestamp - pts[0].timestamp
        if dt <= 1e-4:
            return None

        dx = pts[-1].x - pts[0].x
        dy = pts[-1].y - pts[0].y
        net_disp = math.hypot(dx, dy)
        avg_speed = net_disp / dt

        if (
            net_disp < self.config.swipe_min_displacement
            or avg_speed < self.config.swipe_min_velocity
        ):
            return None

        path_len = sum(
            math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y)
            for i in range(1, len(pts))
        )
        straightness = net_disp / max(path_len, 1e-6)
        if straightness < self.config.swipe_straightness_ratio:
            return None

        if abs(dx) >= abs(dy):
            gesture = "swipe_right" if dx > 0 else "swipe_left"
        else:
            gesture = "swipe_down" if dy > 0 else "swipe_up"

        conf = min(0.95, 0.65 + 0.30 * min(1.0, straightness))
        return DynamicGestureResult(
            hand=side,
            gesture=gesture,
            detected=True,
            completed=True,
            confidence=round(conf, 3),
            duration_sec=round(dt, 3),
            velocity=vel,
            acceleration=acc,
            direction=direction,
        )

    def _check_wave(
        self,
        side: str,
        state: _HandTemporalState,
        vel: Tuple[float, float, float],
        acc: Tuple[float, float],
        direction: str,
    ) -> Optional[DynamicGestureResult]:
        pts = list(state.samples)
        if len(pts) < 8:
            return None
        xs = [p.x for p in pts]
        amplitude = max(xs) - min(xs)
        if amplitude < self.config.wave_min_amplitude:
            return None

        reversals = 0
        last_sign = 0
        for i in range(1, len(xs)):
            step = xs[i] - xs[i - 1]
            if abs(step) < 0.008:
                continue
            sign = 1 if step > 0 else -1
            if last_sign != 0 and sign != last_sign:
                reversals += 1
            last_sign = sign

        if reversals < self.config.wave_min_reversals:
            return None

        dt = pts[-1].timestamp - pts[0].timestamp
        conf = min(0.93, 0.65 + 0.08 * reversals)
        return DynamicGestureResult(
            hand=side,
            gesture="wave",
            detected=True,
            completed=True,
            confidence=round(conf, 3),
            duration_sec=round(dt, 3),
            velocity=vel,
            acceleration=acc,
            direction=direction,
        )

    def _check_circular(
        self,
        side: str,
        state: _HandTemporalState,
        vel: Tuple[float, float, float],
        acc: Tuple[float, float],
        direction: str,
    ) -> Optional[DynamicGestureResult]:
        pts = list(state.samples)
        if len(pts) < 10:
            return None
        cx = sum(p.x for p in pts) / len(pts)
        cy = sum(p.y for p in pts) / len(pts)
        radii = [math.hypot(p.x - cx, p.y - cy) for p in pts]
        if min(radii) < 0.02 or (sum(radii) / len(radii)) < 0.04:
            return None

        total_angle = 0.0
        for i in range(1, len(pts)):
            a1 = math.atan2(pts[i - 1].y - cy, pts[i - 1].x - cx)
            a2 = math.atan2(pts[i].y - cy, pts[i].x - cx)
            diff = a2 - a1
            while diff > math.pi:
                diff -= 2.0 * math.pi
            while diff < -math.pi:
                diff += 2.0 * math.pi
            total_angle += diff

        if abs(total_angle) < self.config.circle_min_angle_rad:
            return None

        # In image coordinates (y down), positive angle sweep is clockwise
        gesture = (
            "circular_clockwise" if total_angle > 0 else "circular_anticlockwise"
        )
        dt = pts[-1].timestamp - pts[0].timestamp
        conf = min(0.94, 0.68 + 0.20 * min(1.0, abs(total_angle) / (2.0 * math.pi)))
        return DynamicGestureResult(
            hand=side,
            gesture=gesture,
            detected=True,
            completed=True,
            confidence=round(conf, 3),
            duration_sec=round(dt, 3),
            velocity=vel,
            acceleration=acc,
            direction=direction,
        )

    def _check_depth_motion(
        self,
        side: str,
        state: _HandTemporalState,
        vel: Tuple[float, float, float],
        acc: Tuple[float, float],
        direction: str,
    ) -> Optional[DynamicGestureResult]:
        pts = list(state.samples)
        start_scale = pts[0].palm_scale
        end_scale = pts[-1].palm_scale
        if start_scale < 1e-4:
            return None

        rel_change = (end_scale - start_scale) / start_scale
        if abs(rel_change) < self.config.approach_scale_ratio:
            return None

        dt = pts[-1].timestamp - pts[0].timestamp
        gesture = "hand_approaching" if rel_change > 0 else "hand_moving_away"
        conf = min(0.90, 0.65 + 0.25 * min(1.0, abs(rel_change) / 0.5))
        return DynamicGestureResult(
            hand=side,
            gesture=gesture,
            detected=True,
            completed=True,
            confidence=round(conf, 3),
            duration_sec=round(dt, 3),
            velocity=vel,
            acceleration=acc,
            direction=direction,
        )

    def _check_move_and_hold(
        self,
        side: str,
        state: _HandTemporalState,
        vel: Tuple[float, float, float],
        acc: Tuple[float, float],
        direction: str,
    ) -> Optional[DynamicGestureResult]:
        if not state.had_recent_motion:
            return None
        pts = list(state.samples)
        dt = pts[-1].timestamp - pts[0].timestamp
        if dt < self.config.hold_min_duration_sec:
            return None

        xs = [p.x for p in pts]
        ys = [p.y for p in pts]
        span = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        if span > self.config.hold_max_displacement:
            return None

        state.had_recent_motion = False
        return DynamicGestureResult(
            hand=side,
            gesture="move_and_hold",
            detected=True,
            completed=True,
            confidence=0.84,
            duration_sec=round(dt, 3),
            velocity=vel,
            acceleration=acc,
            direction="stationary",
        )

    @staticmethod
    def _extract_metrics(hand: HandLandmarks) -> Tuple[float, float, float, float]:
        lms = hand.landmarks
        palm_x = sum(lms[i].x for i in _PALM_IDS) / len(_PALM_IDS)
        palm_y = sum(lms[i].y for i in _PALM_IDS) / len(_PALM_IDS)
        wrist = lms[_WRIST_ID]
        mid_mcp = lms[_MIDDLE_MCP_ID]
        palm_scale = max(
            math.hypot(mid_mcp.x - wrist.x, mid_mcp.y - wrist.y), 1e-6
        )
        t_tip = lms[_THUMB_TIP_ID]
        i_tip = lms[_INDEX_TIP_ID]
        pinch_ratio = math.hypot(t_tip.x - i_tip.x, t_tip.y - i_tip.y) / palm_scale
        return palm_x, palm_y, palm_scale, pinch_ratio

    @staticmethod
    def _compute_kinematics(
        state: _HandTemporalState,
    ) -> Tuple[float, float, float, float, float]:
        if len(state.samples) < 2:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        p1, p2 = state.samples[-2], state.samples[-1]
        dt = p2.timestamp - p1.timestamp
        if dt <= 1e-6:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        vx = (p2.x - p1.x) / dt
        vy = (p2.y - p1.y) / dt
        vs = (p2.palm_scale - p1.palm_scale) / dt
        ax = (vx - state.prev_velocity[0]) / dt
        ay = (vy - state.prev_velocity[1]) / dt
        state.prev_velocity = (vx, vy)
        return round(vx, 3), round(vy, 3), round(vs, 3), round(ax, 3), round(ay, 3)

    @staticmethod
    def _direction_label(vx: float, vy: float) -> str:
        if math.hypot(vx, vy) < 0.05:
            return "stationary"
        if abs(vx) >= abs(vy):
            return "right" if vx > 0 else "left"
        return "down" if vy > 0 else "up"

    @staticmethod
    def _empty_result(
        side: str,
        vel: Tuple[float, float, float],
        acc: Tuple[float, float],
        direction: str,
    ) -> DynamicGestureResult:
        return DynamicGestureResult(
            hand=side,
            gesture="none",
            detected=False,
            completed=False,
            confidence=0.0,
            duration_sec=0.0,
            velocity=vel,
            acceleration=acc,
            direction=direction,
        )
