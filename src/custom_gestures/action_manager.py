"""Secure custom gesture-to-action assignment and execution engine."""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

from src.recognition.prediction_smoother import StabilizedGestureOutput

logger = logging.getLogger(__name__)


class ActionType(str, Enum):
    """Approved, safe built-in action types."""

    NOTIFICATION = "notification"
    PRINT_MESSAGE = "print_message"
    INTERNAL_EVENT = "internal_event"
    PLAY_SOUND = "play_sound"
    APP_CALLBACK = "app_callback"


class ActionSecurityError(Exception):
    """Raised when an action configuration violates security policy."""


@dataclass(frozen=True)
class ActionAssignment:
    """Persistent mapping from a gesture to an approved application action."""

    assignment_id: str
    gesture_name: str
    target: str  # "Left", "Right", "Combined", or "any"
    action_type: ActionType
    params: Dict[str, Any]
    enabled: bool = True
    trigger_on: str = "started"  # "started" or "held"
    cooldown_sec: float = 1.0
    min_confidence: float = 0.65
    requires_authorization: bool = False
    authorized: bool = True
    created_at: str = ""


@dataclass(frozen=True)
class ActionExecutionResult:
    """Result of executing (or skipping) an assigned action."""

    assignment_id: str
    gesture_name: str
    action_type: str
    executed: bool
    message: str
    timestamp: float


class ActionManager:
    """Manages gesture-to-action bindings and safe, cooldown-gated execution."""

    def __init__(
        self,
        db_path: str = "datasets/gestureai_studio.db",
        approved_sounds_dir: Optional[str] = None,
    ) -> None:
        """Initialize SQLite action store, callback registry, and cooldown tracker."""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.approved_sounds_dir = (
            Path(approved_sounds_dir).resolve() if approved_sounds_dir else None
        )
        self._callbacks: Dict[str, Callable[[Dict[str, Any]], Any]] = {}
        self._event_listeners: List[Callable[[str, Dict[str, Any]], None]] = []
        self._last_executed: Dict[str, float] = {}
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS action_assignments (
                    assignment_id TEXT PRIMARY KEY,
                    gesture_name TEXT NOT NULL,
                    target TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    trigger_on TEXT NOT NULL DEFAULT 'started',
                    cooldown_sec REAL NOT NULL DEFAULT 1.0,
                    min_confidence REAL NOT NULL DEFAULT 0.65,
                    requires_authorization INTEGER NOT NULL DEFAULT 0,
                    authorized INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                )
                """
            )

    def register_callback(
        self, name: str, callback: Callable[[Dict[str, Any]], Any]
    ) -> None:
        """Register a safe, pre-approved application callback by name."""
        clean = name.strip()
        if not clean:
            raise ValueError("Callback name cannot be empty.")
        self._callbacks[clean] = callback

    def register_event_listener(
        self, listener: Callable[[str, Dict[str, Any]], None]
    ) -> None:
        """Subscribe to internal application events triggered by gestures."""
        self._event_listeners.append(listener)

    def assign_action(
        self,
        gesture_name: str,
        action_type: ActionType,
        params: Optional[Dict[str, Any]] = None,
        target: str = "any",
        enabled: bool = True,
        trigger_on: str = "started",
        cooldown_sec: float = 1.0,
        min_confidence: float = 0.65,
        requires_authorization: bool = False,
        authorized: bool = True,
    ) -> ActionAssignment:
        """Validate and persist a new gesture-to-action assignment."""
        clean_gesture = gesture_name.strip()
        if not clean_gesture:
            raise ValueError("gesture_name cannot be empty.")
        if target not in ("Left", "Right", "Combined", "any"):
            raise ValueError("target must be 'Left', 'Right', 'Combined', or 'any'.")
        if trigger_on not in ("started", "held"):
            raise ValueError("trigger_on must be 'started' or 'held'.")
        if cooldown_sec < 0.0:
            raise ValueError("cooldown_sec must be non-negative.")

        clean_params = dict(params or {})
        self._validate_action_params(action_type, clean_params)

        aid = f"act_{uuid.uuid4().hex[:10]}"
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO action_assignments (
                    assignment_id, gesture_name, target, action_type, params_json,
                    enabled, trigger_on, cooldown_sec, min_confidence,
                    requires_authorization, authorized, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    clean_gesture,
                    target,
                    action_type.value,
                    json.dumps(clean_params),
                    int(enabled),
                    trigger_on,
                    float(cooldown_sec),
                    float(min_confidence),
                    int(requires_authorization),
                    int(authorized),
                    now,
                ),
            )
        return self.get_assignment(aid)

    def get_assignment(self, assignment_id: str) -> ActionAssignment:
        """Fetch an action assignment by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM action_assignments WHERE assignment_id = ?",
                (assignment_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Action assignment '{assignment_id}' not found.")
        return self._row_to_assignment(row)

    def list_assignments(self) -> List[ActionAssignment]:
        """List all configured action assignments."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM action_assignments ORDER BY created_at ASC"
            ).fetchall()
        return [self._row_to_assignment(r) for r in rows]

    def set_enabled(self, assignment_id: str, enabled: bool) -> ActionAssignment:
        """Enable or disable an action assignment."""
        self.get_assignment(assignment_id)
        with self._connect() as conn:
            conn.execute(
                "UPDATE action_assignments SET enabled = ? WHERE assignment_id = ?",
                (int(enabled), assignment_id),
            )
        return self.get_assignment(assignment_id)

    def remove_action(self, assignment_id: str) -> bool:
        """Delete an action assignment."""
        self._last_executed.pop(assignment_id, None)
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM action_assignments WHERE assignment_id = ?",
                (assignment_id,),
            )
            return cur.rowcount > 0

    def preview_action(self, assignment_id: str) -> ActionExecutionResult:
        """Execute a one-off preview of an assignment (ignoring gesture trigger)."""
        a = self.get_assignment(assignment_id)
        return self._execute(a, timestamp=0.0, bypass_cooldown=True)

    def process_output(
        self, stabilized: StabilizedGestureOutput
    ) -> List[ActionExecutionResult]:
        """Evaluate stabilized gesture events/states and execute matching actions."""
        assignments = [a for a in self.list_assignments() if a.enabled]
        if not assignments:
            return []

        ts = stabilized.raw.timestamp
        results: List[ActionExecutionResult] = []

        # 1. Edge-triggered ('started') actions from StabilizedGestureOutput.events
        for event in stabilized.events:
            if event.event_type != "started":
                continue
            for a in assignments:
                if (
                    a.trigger_on == "started"
                    and a.gesture_name == event.gesture
                    and a.target in ("any", event.target)
                    and event.confidence >= a.min_confidence
                ):
                    results.append(self._execute(a, timestamp=ts))

        # 2. Continuous ('held') actions
        held_map = {
            "Left": (stabilized.left_gesture, stabilized.left_confidence),
            "Right": (stabilized.right_gesture, stabilized.right_confidence),
            "Combined": (stabilized.combined_gesture, stabilized.combined_confidence),
        }
        for target_name, (g_name, conf) in held_map.items():
            if not g_name or g_name in ("none", "unknown"):
                continue
            for a in assignments:
                if (
                    a.trigger_on == "held"
                    and a.gesture_name == g_name
                    and a.target in ("any", target_name)
                    and conf >= a.min_confidence
                ):
                    results.append(self._execute(a, timestamp=ts))

        return results

    def _execute(
        self,
        a: ActionAssignment,
        timestamp: float,
        bypass_cooldown: bool = False,
    ) -> ActionExecutionResult:
        if a.requires_authorization and not a.authorized:
            return ActionExecutionResult(
                assignment_id=a.assignment_id,
                gesture_name=a.gesture_name,
                action_type=a.action_type.value,
                executed=False,
                message="Skipped: action requires explicit authorization.",
                timestamp=timestamp,
            )

        last_ts = self._last_executed.get(a.assignment_id, -1e9)
        if not bypass_cooldown and (timestamp - last_ts) < a.cooldown_sec:
            return ActionExecutionResult(
                assignment_id=a.assignment_id,
                gesture_name=a.gesture_name,
                action_type=a.action_type.value,
                executed=False,
                message="Skipped: cooldown active.",
                timestamp=timestamp,
            )

        msg = self._dispatch_safe(a)
        if not bypass_cooldown:
            self._last_executed[a.assignment_id] = timestamp

        return ActionExecutionResult(
            assignment_id=a.assignment_id,
            gesture_name=a.gesture_name,
            action_type=a.action_type.value,
            executed=True,
            message=msg,
            timestamp=timestamp,
        )

    def _dispatch_safe(self, a: ActionAssignment) -> str:
        if a.action_type == ActionType.NOTIFICATION:
            title = str(a.params.get("title", "GestureAI"))
            body = str(a.params.get("message", f"Gesture '{a.gesture_name}' detected"))
            logger.info("[NOTIFICATION] %s: %s", title, body)
            return f"{title}: {body}"

        if a.action_type == ActionType.PRINT_MESSAGE:
            text = str(a.params.get("message", f"Triggered: {a.gesture_name}"))
            print(text)
            return text

        if a.action_type == ActionType.INTERNAL_EVENT:
            event_name = str(a.params.get("event_name", a.gesture_name))
            payload = dict(a.params.get("payload", {}))
            for listener in self._event_listeners:
                listener(event_name, payload)
            return f"Emitted event '{event_name}'"

        if a.action_type == ActionType.PLAY_SOUND:
            sound_path = self._validate_sound_path(str(a.params.get("sound_path", "")))
            try:
                import winsound  # Windows stdlib

                winsound.PlaySound(
                    str(sound_path),
                    winsound.SND_FILENAME | winsound.SND_ASYNC,
                )
            except Exception as exc:
                logger.warning("Sound playback unavailable: %s", exc)
            return f"Played sound '{sound_path.name}'"

        if a.action_type == ActionType.APP_CALLBACK:
            cb_name = str(a.params.get("callback_name", ""))
            if cb_name not in self._callbacks:
                raise ActionSecurityError(
                    f"Callback '{cb_name}' is not registered in allowlist."
                )
            self._callbacks[cb_name](dict(a.params.get("args", {})))
            return f"Executed callback '{cb_name}'"

        raise ActionSecurityError(f"Unsupported action type: {a.action_type}")

    def _validate_action_params(
        self, action_type: ActionType, params: Dict[str, Any]
    ) -> None:
        if action_type == ActionType.PLAY_SOUND:
            raw = str(params.get("sound_path", "")).strip()
            if not raw:
                raise ActionSecurityError("PLAY_SOUND requires 'sound_path'.")
            self._validate_sound_path(raw)
        elif action_type == ActionType.APP_CALLBACK:
            cb_name = str(params.get("callback_name", "")).strip()
            if not cb_name:
                raise ActionSecurityError("APP_CALLBACK requires 'callback_name'.")

    def _validate_sound_path(self, raw_path: str) -> Path:
        path = Path(raw_path).resolve()
        if path.suffix.lower() != ".wav":
            raise ActionSecurityError("Only local .wav sound files are permitted.")
        if self.approved_sounds_dir is not None:
            try:
                path.relative_to(self.approved_sounds_dir)
            except ValueError as exc:
                raise ActionSecurityError(
                    "Sound path must reside inside approved_sounds_dir."
                ) from exc
        return path

    @staticmethod
    def _row_to_assignment(row: sqlite3.Row) -> ActionAssignment:
        return ActionAssignment(
            assignment_id=row["assignment_id"],
            gesture_name=row["gesture_name"],
            target=row["target"],
            action_type=ActionType(row["action_type"]),
            params=json.loads(row["params_json"]),
            enabled=bool(row["enabled"]),
            trigger_on=row["trigger_on"],
            cooldown_sec=float(row["cooldown_sec"]),
            min_confidence=float(row["min_confidence"]),
            requires_authorization=bool(row["requires_authorization"]),
            authorized=bool(row["authorized"]),
            created_at=row["created_at"],
        )
