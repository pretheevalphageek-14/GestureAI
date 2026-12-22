"""Two-hand advanced shortcut manager with conflict prevention and confirmation."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.gesture_os.os_core import (
    GestureOSContext,
    GestureOSDispatcher,
    OSActionResult,
    OSExecutionState,
)
from src.recognition.prediction_smoother import StabilizedGestureOutput
from src.tracking.landmark_tracker import TrackedHandsFrame


class ShortcutConflictError(Exception):
    """Raised when a two-hand shortcut conflicts with an existing mapping."""


@dataclass(frozen=True)
class TwoHandShortcut:
    """Configurable two-hand shortcut binding (symmetric or asymmetric)."""

    shortcut_id: str
    action_name: str
    combined_gesture: Optional[str] = None
    left_gesture: Optional[str] = None
    right_gesture: Optional[str] = None
    confirm_frames: int = 2
    cooldown_sec: float = 0.6
    min_confidence: float = 0.65
    enabled: bool = True
    params: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_symmetric(self) -> bool:
        """Return True if shortcut represents matching/symmetric hand gestures."""
        if self.left_gesture and self.right_gesture:
            return self.left_gesture == self.right_gesture
        return bool(
            self.combined_gesture
            and (
                self.combined_gesture.startswith("both_")
                or "symmetrical" in self.combined_gesture
            )
        )

    @property
    def signature(self) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        return (self.combined_gesture, self.left_gesture, self.right_gesture)


class TwoHandShortcutManager:
    """Evaluates symmetric/asymmetric two-hand shortcuts with conflict detection."""

    def __init__(self, dispatcher: GestureOSDispatcher) -> None:
        """Initialize manager bound to a GestureOSDispatcher."""
        self.dispatcher = dispatcher
        self._shortcuts: Dict[str, TwoHandShortcut] = {}
        self._confirm_counts: Dict[str, int] = {}
        self._last_fired: Dict[str, float] = {}

    def register_shortcut(
        self,
        action_name: str,
        combined_gesture: Optional[str] = None,
        left_gesture: Optional[str] = None,
        right_gesture: Optional[str] = None,
        confirm_frames: int = 2,
        cooldown_sec: float = 0.6,
        min_confidence: float = 0.65,
        params: Optional[Dict[str, Any]] = None,
    ) -> TwoHandShortcut:
        """Register a two-hand shortcut after checking for signature conflicts."""
        if not combined_gesture and not (left_gesture and right_gesture):
            raise ValueError(
                "Provide either combined_gesture or both left_gesture and right_gesture."
            )
        if not self.dispatcher.registry.is_registered(action_name):
            raise ValueError(f"Action '{action_name}' is not registered in dispatcher.")

        sig = (combined_gesture, left_gesture, right_gesture)
        for existing in self._shortcuts.values():
            if existing.enabled and existing.signature == sig:
                raise ShortcutConflictError(
                    f"Shortcut signature {sig} conflicts with existing '{existing.shortcut_id}'."
                )

        sid = f"2h_{uuid.uuid4().hex[:10]}"
        sc = TwoHandShortcut(
            shortcut_id=sid,
            action_name=action_name,
            combined_gesture=combined_gesture,
            left_gesture=left_gesture,
            right_gesture=right_gesture,
            confirm_frames=confirm_frames,
            cooldown_sec=cooldown_sec,
            min_confidence=min_confidence,
            params=dict(params or {}),
        )
        self._shortcuts[sid] = sc
        return sc

    def remove_shortcut(self, shortcut_id: str) -> bool:
        self._confirm_counts.pop(shortcut_id, None)
        self._last_fired.pop(shortcut_id, None)
        return self._shortcuts.pop(shortcut_id, None) is not None

    def list_shortcuts(self) -> List[TwoHandShortcut]:
        return list(self._shortcuts.values())

    def process(
        self,
        stabilized: StabilizedGestureOutput,
        tracked_frame: Optional[TrackedHandsFrame] = None,
    ) -> List[OSActionResult]:
        """Evaluate all enabled two-hand shortcuts; requires both hands present."""
        if self.dispatcher.state != OSExecutionState.ACTIVE:
            return []
        if stabilized.left_gesture is None or stabilized.right_gesture is None:
            self._confirm_counts.clear()
            return []

        ts = stabilized.raw.timestamp
        results: List[OSActionResult] = []

        for sc in self._shortcuts.values():
            if not sc.enabled:
                continue
            matched, conf = self._matches(sc, stabilized)
            if not matched or conf < sc.min_confidence:
                self._confirm_counts[sc.shortcut_id] = 0
                continue

            self._confirm_counts[sc.shortcut_id] = (
                self._confirm_counts.get(sc.shortcut_id, 0) + 1
            )
            if self._confirm_counts[sc.shortcut_id] < sc.confirm_frames:
                continue

            last_ts = self._last_fired.get(sc.shortcut_id, -1e9)
            if (ts - last_ts) < sc.cooldown_sec:
                continue

            ctx = GestureOSContext(
                mapping_id=sc.shortcut_id,
                gesture_name=sc.combined_gesture
                or f"{sc.left_gesture}+{sc.right_gesture}",
                target="Combined",
                confidence=conf,
                timestamp=ts,
                params=sc.params,
                stabilized=stabilized,
                tracked_frame=tracked_frame,
            )
            handler = self.dispatcher.registry.get(sc.action_name)
            msg = handler(ctx) or "ok"
            self._last_fired[sc.shortcut_id] = ts
            self._confirm_counts[sc.shortcut_id] = 0
            results.append(
                OSActionResult(
                    mapping_id=sc.shortcut_id,
                    action_name=sc.action_name,
                    gesture_name=ctx.gesture_name,
                    target="Combined",
                    executed=True,
                    message=msg,
                    timestamp=ts,
                )
            )

        return results

    @staticmethod
    def _matches(
        sc: TwoHandShortcut, stab: StabilizedGestureOutput
    ) -> Tuple[bool, float]:
        if sc.combined_gesture is not None:
            if stab.combined_gesture == sc.combined_gesture:
                return True, stab.combined_confidence
            return False, 0.0
        if (
            stab.left_gesture == sc.left_gesture
            and stab.right_gesture == sc.right_gesture
        ):
            return True, min(stab.left_confidence, stab.right_confidence)
        return False, 0.0
