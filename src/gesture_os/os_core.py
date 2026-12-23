"""Gesture OS Core: central dispatcher, action registry, mapping, and safety state."""

from __future__ import annotations

import logging
import uuid
from collections import deque
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Callable, Deque, Dict, List, Optional

from config.settings import GestureOSConfig
from src.recognition.prediction_smoother import StabilizedGestureOutput
from src.tracking.landmark_tracker import TrackedHandsFrame

logger = logging.getLogger(__name__)


class OSExecutionState(str, Enum):
    """Operational state of the Gesture OS dispatcher."""

    DISABLED = "disabled"
    ACTIVE = "active"
    PAUSED = "paused"
    EMERGENCY_STOPPED = "emergency_stopped"


class GestureOSError(Exception):
    """Base exception for Gesture OS configuration or dispatch errors."""


@dataclass(frozen=True)
class GestureOSContext:
    """Immutable context passed to an OS action handler on trigger."""

    mapping_id: str
    gesture_name: str
    target: str  # "Left", "Right", or "Combined"
    confidence: float
    timestamp: float
    params: Dict[str, Any]
    stabilized: StabilizedGestureOutput
    tracked_frame: Optional[TrackedHandsFrame] = None


@dataclass(frozen=True)
class OSActionResult:
    """Outcome of a single dispatched Gesture OS action."""

    mapping_id: str
    action_name: str
    gesture_name: str
    target: str
    executed: bool
    message: str
    timestamp: float


OSActionHandler = Callable[[GestureOSContext], Optional[str]]


@dataclass(frozen=True)
class GestureMapping:
    """Configurable binding between a recognized gesture and an OS action."""

    mapping_id: str
    gesture_name: str
    action_name: str
    target: str = "any"  # "Left", "Right", "Combined", or "any"
    trigger_on: str = "started"  # "started" or "held"
    cooldown_sec: float = 0.25
    debounce_sec: float = 0.05
    min_confidence: float = 0.65
    enabled: bool = True
    params: Dict[str, Any] = field(default_factory=dict)


class OSActionRegistry:
    """Allowlisted registry of named OS action handlers."""

    def __init__(self) -> None:
        self._handlers: Dict[str, OSActionHandler] = {}

    def register(self, action_name: str, handler: OSActionHandler) -> None:
        """Register an OS action handler under a unique name."""
        clean = action_name.strip()
        if not clean:
            raise ValueError("action_name cannot be empty.")
        if not callable(handler):
            raise TypeError("handler must be callable.")
        self._handlers[clean] = handler

    def unregister(self, action_name: str) -> bool:
        """Remove an action handler by name."""
        return self._handlers.pop(action_name.strip(), None) is not None

    def is_registered(self, action_name: str) -> bool:
        """Return True if action_name is registered."""
        return action_name in self._handlers

    def get(self, action_name: str) -> OSActionHandler:
        """Retrieve a registered handler or raise GestureOSError."""
        if action_name not in self._handlers:
            raise GestureOSError(f"Action '{action_name}' is not registered.")
        return self._handlers[action_name]

    def list_actions(self) -> List[str]:
        """Return sorted list of registered action names."""
        return sorted(self._handlers.keys())


class GestureOSDispatcher:
    """Central coordinator connecting stabilized gestures to OS action handlers."""

    def __init__(
        self,
        config: Optional[GestureOSConfig] = None,
        registry: Optional[OSActionRegistry] = None,
    ) -> None:
        """Initialize dispatcher with safety state, registry, and cooldowns."""
        self.config = config or GestureOSConfig()
        self.registry = registry or OSActionRegistry()
        self.state: OSExecutionState = (
            OSExecutionState.ACTIVE
            if self.config.enabled_on_startup
            else OSExecutionState.DISABLED
        )
        self._mappings: Dict[str, GestureMapping] = {}
        self._last_executed: Dict[str, float] = {}
        self._last_seen_trigger: Dict[str, float] = {}
        self._emergency_listeners: List[Callable[[str], None]] = []
        self.history: Deque[OSActionResult] = deque(maxlen=self.config.max_history)

    def enable(self) -> None:
        """Enable Gesture OS dispatch (unless in emergency stop)."""
        if self.state == OSExecutionState.EMERGENCY_STOPPED:
            raise GestureOSError(
                "Cannot enable while EMERGENCY_STOPPED; call reset_emergency_stop() first."
            )
        self.state = OSExecutionState.ACTIVE
        logger.info("Gesture OS enabled.")

    def disable(self) -> None:
        """Disable Gesture OS dispatch safely."""
        if self.state != OSExecutionState.EMERGENCY_STOPPED:
            self.state = OSExecutionState.DISABLED
            logger.info("Gesture OS disabled.")

    def pause(self) -> None:
        """Temporarily pause Gesture OS dispatch."""
        if self.state == OSExecutionState.ACTIVE:
            self.state = OSExecutionState.PAUSED

    def emergency_stop(self, reason: str = "Emergency stop triggered") -> None:
        """Immediately halt all OS actions and notify emergency listeners."""
        self.state = OSExecutionState.EMERGENCY_STOPPED
        logger.warning("GESTURE OS EMERGENCY STOP: %s", reason)
        for listener in self._emergency_listeners:
            try:
                listener(reason)
            except Exception as exc:
                logger.error("Emergency listener error: %s", exc)

    def reset_emergency_stop(self) -> None:
        """Clear emergency stop and return to DISABLED state for safe re-enabling."""
        if self.state == OSExecutionState.EMERGENCY_STOPPED:
            self.state = OSExecutionState.DISABLED
            self._last_executed.clear()
            self._last_seen_trigger.clear()
            logger.info("Emergency stop cleared; Gesture OS is now DISABLED.")

    def register_emergency_listener(self, listener: Callable[[str], None]) -> None:
        """Subscribe a callback to be notified on emergency stop (e.g., release drag)."""
        self._emergency_listeners.append(listener)

    def add_mapping(
        self,
        gesture_name: str,
        action_name: str,
        target: str = "any",
        trigger_on: str = "started",
        cooldown_sec: Optional[float] = None,
        debounce_sec: Optional[float] = None,
        min_confidence: Optional[float] = None,
        enabled: bool = True,
        params: Optional[Dict[str, Any]] = None,
        mapping_id: Optional[str] = None,
    ) -> GestureMapping:
        """Validate and register a gesture-to-action mapping."""
        clean_g = gesture_name.strip()
        if not clean_g:
            raise ValueError("gesture_name cannot be empty.")
        if not self.registry.is_registered(action_name):
            raise GestureOSError(
                f"Cannot map '{clean_g}' to unregistered action '{action_name}'."
            )
        if target not in ("Left", "Right", "Combined", "any"):
            raise ValueError("target must be 'Left', 'Right', 'Combined', or 'any'.")
        if trigger_on not in ("started", "held"):
            raise ValueError("trigger_on must be 'started' or 'held'.")

        cd = self.config.default_cooldown_sec if cooldown_sec is None else cooldown_sec
        db = self.config.default_debounce_sec if debounce_sec is None else debounce_sec
        mc = self.config.default_min_confidence if min_confidence is None else min_confidence
        if cd < 0.0 or db < 0.0:
            raise ValueError("cooldown_sec and debounce_sec must be non-negative.")
        if not 0.0 <= mc <= 1.0:
            raise ValueError("min_confidence must be between 0.0 and 1.0.")

        mid = mapping_id or f"map_{uuid.uuid4().hex[:10]}"
        mapping = GestureMapping(
            mapping_id=mid,
            gesture_name=clean_g,
            action_name=action_name,
            target=target,
            trigger_on=trigger_on,
            cooldown_sec=cd,
            debounce_sec=db,
            min_confidence=mc,
            enabled=enabled,
            params=dict(params or {}),
        )
        self._mappings[mid] = mapping
        return mapping

    def remove_mapping(self, mapping_id: str) -> bool:
        """Remove a gesture mapping by ID."""
        self._last_executed.pop(mapping_id, None)
        self._last_seen_trigger.pop(mapping_id, None)
        return self._mappings.pop(mapping_id, None) is not None

    def list_mappings(self) -> List[GestureMapping]:
        """Return all configured gesture mappings."""
        return list(self._mappings.values())

    def set_mapping_enabled(self, mapping_id: str, enabled: bool) -> bool:
        """Enable or disable a configured gesture mapping by ID."""
        cur = self._mappings.get(mapping_id)
        if cur is None:
            return False
        self._mappings[mapping_id] = replace(cur, enabled=bool(enabled))
        return True

    def process(
        self,
        stabilized: StabilizedGestureOutput,
        tracked_frame: Optional[TrackedHandsFrame] = None,
    ) -> List[OSActionResult]:
        """Dispatch OS actions for stabilized events and held states."""
        if self.state != OSExecutionState.ACTIVE:
            return []

        ts = stabilized.raw.timestamp
        results: List[OSActionResult] = []
        active_mappings = [m for m in self._mappings.values() if m.enabled]

        # 1. Edge-triggered ('started') events
        for event in stabilized.events:
            if event.event_type != "started":
                continue
            for m in active_mappings:
                if (
                    m.trigger_on == "started"
                    and m.gesture_name == event.gesture
                    and m.target in ("any", event.target)
                    and event.confidence >= m.min_confidence
                ):
                    results.append(
                        self._dispatch(
                            m,
                            event.target,
                            event.confidence,
                            ts,
                            stabilized,
                            tracked_frame,
                        )
                    )

        # 2. Continuous ('held') gestures for Left, Right, and Combined
        held_targets = (
            ("Left", stabilized.left_gesture, stabilized.left_confidence),
            ("Right", stabilized.right_gesture, stabilized.right_confidence),
            ("Combined", stabilized.combined_gesture, stabilized.combined_confidence),
        )
        for target_name, g_name, conf in held_targets:
            if not g_name or g_name in ("none", "unknown"):
                continue
            for m in active_mappings:
                if (
                    m.trigger_on == "held"
                    and m.gesture_name == g_name
                    and m.target in ("any", target_name)
                    and conf >= m.min_confidence
                ):
                    results.append(
                        self._dispatch(
                            m, target_name, conf, ts, stabilized, tracked_frame
                        )
                    )

        return results

    def _dispatch(
        self,
        mapping: GestureMapping,
        target: str,
        confidence: float,
        timestamp: float,
        stabilized: StabilizedGestureOutput,
        tracked_frame: Optional[TrackedHandsFrame],
    ) -> OSActionResult:
        # Debounce check (prevents rapid bounce)
        last_seen = self._last_seen_trigger.get(mapping.mapping_id)
        self._last_seen_trigger[mapping.mapping_id] = timestamp
        if (
            mapping.debounce_sec > 0.0
            and last_seen is not None
            and (timestamp - last_seen) < mapping.debounce_sec
        ):
            res = OSActionResult(
                mapping.mapping_id,
                mapping.action_name,
                mapping.gesture_name,
                target,
                False,
                "Debounced.",
                timestamp,
            )
            self.history.append(res)
            return res

        # Cooldown check
        last_exec = self._last_executed.get(mapping.mapping_id, -1e9)
        if (timestamp - last_exec) < mapping.cooldown_sec:
            res = OSActionResult(
                mapping.mapping_id,
                mapping.action_name,
                mapping.gesture_name,
                target,
                False,
                "Cooldown active.",
                timestamp,
            )
            self.history.append(res)
            return res

        ctx = GestureOSContext(
            mapping_id=mapping.mapping_id,
            gesture_name=mapping.gesture_name,
            target=target,
            confidence=confidence,
            timestamp=timestamp,
            params=mapping.params,
            stabilized=stabilized,
            tracked_frame=tracked_frame,
        )

        try:
            handler = self.registry.get(mapping.action_name)
            msg = handler(ctx) or "ok"
            self._last_executed[mapping.mapping_id] = timestamp
            res = OSActionResult(
                mapping.mapping_id,
                mapping.action_name,
                mapping.gesture_name,
                target,
                True,
                msg,
                timestamp,
            )
        except Exception as exc:
            logger.error(
                "OS action '%s' failed safely: %s", mapping.action_name, exc
            )
            res = OSActionResult(
                mapping.mapping_id,
                mapping.action_name,
                mapping.gesture_name,
                target,
                False,
                f"Handler error: {exc}",
                timestamp,
            )

        self.history.append(res)
        return res
