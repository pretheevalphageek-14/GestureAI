"""Custom gesture creation, metadata validation, and SQLite persistence."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


class GestureCategory(str, Enum):
    """Supported custom gesture categories across single and dual hands."""

    STATIC_SINGLE_HAND = "static_single_hand"
    DYNAMIC_SINGLE_HAND = "dynamic_single_hand"
    STATIC_DUAL_HAND = "static_dual_hand"
    DYNAMIC_DUAL_HAND = "dynamic_dual_hand"

    @property
    def gesture_type(self) -> str:
        """Return 'static' or 'dynamic'."""
        return "static" if "static" in self.value else "dynamic"

    @property
    def hand_mode(self) -> str:
        """Return 'single_hand' or 'dual_hand'."""
        return "dual_hand" if "dual" in self.value else "single_hand"

    @property
    def is_dual_hand(self) -> bool:
        """Return True if this category requires both hands."""
        return self.hand_mode == "dual_hand"


class HandednessRequirement(str, Enum):
    """Which hand(s) a custom gesture expects."""

    LEFT = "left"
    RIGHT = "right"
    EITHER = "either"
    BOTH = "both"


class TrainingStatus(str, Enum):
    """Lifecycle status of a custom gesture definition."""

    UNTRAINED = "untrained"
    COLLECTING = "collecting"
    READY = "ready"
    TRAINED = "trained"
    FAILED = "failed"


class GestureManagementError(Exception):
    """Base error for custom gesture creation and management."""


class DuplicateGestureError(GestureManagementError):
    """Raised when a gesture ID or name already exists."""


class GestureNotFoundError(GestureManagementError):
    """Raised when a requested gesture ID does not exist."""


@dataclass(frozen=True)
class CustomGestureDefinition:
    """Persistent definition and metadata for a user-created custom gesture."""

    gesture_id: str
    name: str
    description: str
    category: GestureCategory
    handedness: HandednessRequirement
    created_at: str
    updated_at: str
    training_status: TrainingStatus = TrainingStatus.UNTRAINED
    dataset_ref: Optional[str] = None
    model_ref: Optional[str] = None
    version: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize gesture definition to a dictionary."""
        return {
            "gesture_id": self.gesture_id,
            "name": self.name,
            "description": self.description,
            "category": self.category.value,
            "gesture_type": self.category.gesture_type,
            "hand_mode": self.category.hand_mode,
            "handedness": self.handedness.value,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "training_status": self.training_status.value,
            "dataset_ref": self.dataset_ref,
            "model_ref": self.model_ref,
            "version": self.version,
            "metadata": dict(self.metadata),
        }


class CustomGestureManager:
    """Manages creation, editing, deletion, and listing of custom gestures."""

    def __init__(self, db_path: str = "datasets/gestureai_studio.db") -> None:
        """Initialize SQLite-backed gesture registry."""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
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
                CREATE TABLE IF NOT EXISTS custom_gestures (
                    gesture_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    description TEXT NOT NULL,
                    category TEXT NOT NULL,
                    handedness TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    training_status TEXT NOT NULL,
                    dataset_ref TEXT,
                    model_ref TEXT,
                    version INTEGER NOT NULL DEFAULT 1,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )

    def create_gesture(
        self,
        name: str,
        category: GestureCategory,
        description: str = "",
        handedness: Optional[HandednessRequirement] = None,
        metadata: Optional[Dict[str, Any]] = None,
        gesture_id: Optional[str] = None,
    ) -> CustomGestureDefinition:
        """Create and persist a new custom gesture definition."""
        clean_name = self._validate_name(name)
        resolved_hand = self._resolve_handedness(category, handedness)
        gid = (gesture_id or f"gst_{uuid.uuid4().hex[:12]}").strip()
        if not gid:
            raise ValueError("gesture_id cannot be empty.")

        now = self._utc_now()
        meta_dict = dict(metadata or {})

        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO custom_gestures (
                        gesture_id, name, description, category, handedness,
                        created_at, updated_at, training_status, dataset_ref,
                        model_ref, version, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        gid,
                        clean_name,
                        description.strip(),
                        category.value,
                        resolved_hand.value,
                        now,
                        now,
                        TrainingStatus.UNTRAINED.value,
                        None,
                        None,
                        1,
                        json.dumps(meta_dict),
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise DuplicateGestureError(
                f"Gesture with id '{gid}' or name '{clean_name}' already exists."
            ) from exc

        return self.get_gesture(gid)

    def get_gesture(self, gesture_id: str) -> CustomGestureDefinition:
        """Retrieve a custom gesture by its unique ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM custom_gestures WHERE gesture_id = ?", (gesture_id,)
            ).fetchone()
        if row is None:
            raise GestureNotFoundError(f"Custom gesture '{gesture_id}' not found.")
        return self._row_to_definition(row)

    def get_by_name(self, name: str) -> Optional[CustomGestureDefinition]:
        """Look up a custom gesture by name (case-insensitive)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM custom_gestures WHERE name = ? COLLATE NOCASE",
                (name.strip(),),
            ).fetchone()
        return self._row_to_definition(row) if row is not None else None

    def list_gestures(
        self, category: Optional[GestureCategory] = None
    ) -> List[CustomGestureDefinition]:
        """List all custom gestures, optionally filtered by category."""
        with self._connect() as conn:
            if category is not None:
                rows = conn.execute(
                    "SELECT * FROM custom_gestures WHERE category = ? ORDER BY created_at ASC",
                    (category.value,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM custom_gestures ORDER BY created_at ASC"
                ).fetchall()
        return [self._row_to_definition(r) for r in rows]

    def update_gesture(
        self,
        gesture_id: str,
        name: Optional[str] = None,
        description: Optional[str] = None,
        handedness: Optional[HandednessRequirement] = None,
        training_status: Optional[TrainingStatus] = None,
        dataset_ref: Optional[str] = None,
        model_ref: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CustomGestureDefinition:
        """Update an existing gesture's metadata and increment its version."""
        current = self.get_gesture(gesture_id)
        new_name = self._validate_name(name) if name is not None else current.name
        new_desc = description.strip() if description is not None else current.description
        new_hand = (
            self._resolve_handedness(current.category, handedness)
            if handedness is not None
            else current.handedness
        )
        new_status = training_status or current.training_status
        new_ds = dataset_ref if dataset_ref is not None else current.dataset_ref
        new_model = model_ref if model_ref is not None else current.model_ref
        new_meta = dict(metadata) if metadata is not None else current.metadata
        new_version = current.version + 1
        now = self._utc_now()

        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE custom_gestures
                    SET name = ?, description = ?, handedness = ?, updated_at = ?,
                        training_status = ?, dataset_ref = ?, model_ref = ?,
                        version = ?, metadata_json = ?
                    WHERE gesture_id = ?
                    """,
                    (
                        new_name,
                        new_desc,
                        new_hand.value,
                        now,
                        new_status.value,
                        new_ds,
                        new_model,
                        new_version,
                        json.dumps(new_meta),
                        gesture_id,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise DuplicateGestureError(
                f"Another gesture named '{new_name}' already exists."
            ) from exc

        return self.get_gesture(gesture_id)

    def delete_gesture(self, gesture_id: str) -> bool:
        """Delete a custom gesture by ID. Returns True if deleted."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM custom_gestures WHERE gesture_id = ?", (gesture_id,)
            )
            return cursor.rowcount > 0

    @staticmethod
    def _validate_name(name: str) -> str:
        clean = name.strip()
        if not clean:
            raise ValueError("Gesture name cannot be empty.")
        if len(clean) > 64:
            raise ValueError("Gesture name must be 64 characters or fewer.")
        return clean

    @staticmethod
    def _resolve_handedness(
        category: GestureCategory,
        handedness: Optional[HandednessRequirement],
    ) -> HandednessRequirement:
        if category.is_dual_hand:
            if handedness is not None and handedness != HandednessRequirement.BOTH:
                raise ValueError(
                    f"Category '{category.value}' requires handedness='both'."
                )
            return HandednessRequirement.BOTH

        if handedness is None:
            return HandednessRequirement.EITHER
        if handedness == HandednessRequirement.BOTH:
            raise ValueError(
                f"Single-hand category '{category.value}' cannot use handedness='both'."
            )
        return handedness

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _row_to_definition(row: sqlite3.Row) -> CustomGestureDefinition:
        return CustomGestureDefinition(
            gesture_id=row["gesture_id"],
            name=row["name"],
            description=row["description"],
            category=GestureCategory(row["category"]),
            handedness=HandednessRequirement(row["handedness"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            training_status=TrainingStatus(row["training_status"]),
            dataset_ref=row["dataset_ref"],
            model_ref=row["model_ref"],
            version=int(row["version"]),
            metadata=json.loads(row["metadata_json"]),
        )
