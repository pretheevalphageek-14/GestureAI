"""Safe multi-step gesture sequence automation engine."""

from __future__ import annotations

import uuid
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

ALLOWED_AUTOMATION_ACTIONS = frozenset(
    {
        "notify",
        "switch_mode",
        "isl_confirm_speak",
        "gesture_os_disable",
        "custom_callback",
    }
)


@dataclass(frozen=True)
class AutomationRule:
    """User-defined gesture sequence workflow rule."""

    rule_id: str
    name: str
    sequence: Tuple[str, ...]
    action_type: str
    action_param: str = ""
    required_mode: Optional[str] = None
    max_window_sec: float = 3.0
    requires_confirmation: bool = False
    enabled: bool = True


@dataclass(frozen=True)
class AutomationEvent:
    """Recorded execution (or pending confirmation) of an automation workflow."""

    event_id: str
    rule_id: str
    rule_name: str
    action_type: str
    status: str  # "executed", "pending_confirmation", "blocked"
    timestamp: str
    detail: str


class GestureAutomationEngine:
    """Matches multi-step gesture sequences and runs allowlisted safe actions."""

    def __init__(self) -> None:
        self._rules: Dict[str, AutomationRule] = {}
        self._recent_gestures: Deque[Tuple[float, str]] = deque(maxlen=16)
        self._history: Deque[AutomationEvent] = deque(maxlen=50)
        self._last_trigger_ts: Dict[str, float] = {}
        self._callbacks: Dict[str, Callable[[str], None]] = {}

    def register_callback(self, name: str, fn: Callable[[str], None]) -> None:
        self._callbacks[name] = fn

    def add_rule(
        self,
        *,
        name: str,
        sequence: List[str],
        action_type: str,
        action_param: str = "",
        required_mode: Optional[str] = None,
        max_window_sec: float = 3.0,
        requires_confirmation: bool = False,
        enabled: bool = True,
    ) -> AutomationRule:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Automation rule name cannot be empty.")
        clean_seq = tuple(s.strip() for s in sequence if s.strip())
        if len(clean_seq) < 2:
            raise ValueError("Automation sequence must contain at least 2 gestures.")
        if action_type not in ALLOWED_AUTOMATION_ACTIONS:
            raise ValueError(
                f"Unsupported action_type '{action_type}'. Allowed: {sorted(ALLOWED_AUTOMATION_ACTIONS)}"
            )
        rule = AutomationRule(
            rule_id=f"auto_{uuid.uuid4().hex[:8]}",
            name=clean_name,
            sequence=clean_seq,
            action_type=action_type,
            action_param=action_param,
            required_mode=required_mode,
            max_window_sec=max(0.5, float(max_window_sec)),
            requires_confirmation=bool(requires_confirmation),
            enabled=bool(enabled),
        )
        self._rules[rule.rule_id] = rule
        return rule

    def list_rules(self) -> List[Dict[str, Any]]:
        return [asdict(r) for r in self._rules.values()]

    def delete_rule(self, rule_id: str) -> bool:
        return self._rules.pop(rule_id, None) is not None

    def list_history(self) -> List[Dict[str, Any]]:
        return [asdict(h) for h in self._history]

    def process_gesture(
        self,
        gesture: str,
        timestamp: float,
        active_mode: str = "recognition",
        confirmed: bool = False,
    ) -> List[AutomationEvent]:
        """Record a gesture and evaluate all enabled multi-step automation rules."""
        if gesture in ("none", "unknown", ""):
            return []

        if not self._recent_gestures or self._recent_gestures[-1][1] != gesture:
            self._recent_gestures.append((timestamp, gesture))

        triggered: List[AutomationEvent] = []
        recent = list(self._recent_gestures)

        for rule in self._rules.values():
            if not rule.enabled:
                continue
            if rule.required_mode and rule.required_mode != active_mode:
                continue
            n = len(rule.sequence)
            if len(recent) < n:
                continue
            window = recent[-n:]
            if tuple(g for _, g in window) != rule.sequence:
                continue
            if (window[-1][0] - window[0][0]) > rule.max_window_sec:
                continue
            if (timestamp - self._last_trigger_ts.get(rule.rule_id, -1e9)) < 1.5:
                continue

            self._last_trigger_ts[rule.rule_id] = timestamp
            if rule.requires_confirmation and not confirmed:
                ev = AutomationEvent(
                    event_id=f"aev_{uuid.uuid4().hex[:8]}",
                    rule_id=rule.rule_id,
                    rule_name=rule.name,
                    action_type=rule.action_type,
                    status="pending_confirmation",
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    detail=f"Awaiting confirmation for '{rule.action_type}'",
                )
            else:
                cb = self._callbacks.get(rule.action_type)
                if cb is not None:
                    cb(rule.action_param)
                ev = AutomationEvent(
                    event_id=f"aev_{uuid.uuid4().hex[:8]}",
                    rule_id=rule.rule_id,
                    rule_name=rule.name,
                    action_type=rule.action_type,
                    status="executed",
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    detail=f"Sequence {' -> '.join(rule.sequence)} executed",
                )
            self._history.appendleft(ev)
            triggered.append(ev)

        return triggered
