"""Dataset labeling, filtering, class-imbalance checks, and annotation history."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from src.custom_gestures.dataset_collector import (
    DatasetCollector,
    DatasetError,
    DatasetSampleRecord,
)
from src.custom_gestures.gesture_manager import CustomGestureManager


@dataclass(frozen=True)
class AnnotationEvent:
    """Audit record for a dataset label change or sample deletion."""

    event_id: int
    dataset_name: str
    sample_id: str
    action: str
    old_label: Optional[str]
    new_label: Optional[str]
    reason: str
    created_at: str


@dataclass(frozen=True)
class DatasetStatistics:
    """Summary statistics and class-balance diagnostics for a dataset."""

    total_samples: int
    counts_by_label: Dict[str, int]
    counts_by_handedness: Dict[str, int]
    counts_by_type: Dict[str, int]
    session_count: int
    imbalance_ratio: float
    imbalance_warnings: tuple[str, ...]


class DatasetLabeler:
    """Manages sample labels, filtering, consistency checks, and audit history."""

    def __init__(self, collector: DatasetCollector) -> None:
        """Initialize labeler attached to an existing DatasetCollector."""
        self.collector = collector
        self.db_path = collector.db_path
        self.dataset_name = collector.dataset_name
        self._init_history_table()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_history_table(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS annotation_history (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_name TEXT NOT NULL,
                    sample_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    old_label TEXT,
                    new_label TEXT,
                    reason TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )

    def relabel_sample(
        self,
        sample_id: str,
        new_label: str,
        new_gesture_id: Optional[str] = None,
        reason: str = "",
    ) -> DatasetSampleRecord:
        """Correct or assign a new label (and optional gesture_id) to a sample."""
        clean_label = new_label.strip()
        if not clean_label:
            raise ValueError("new_label cannot be empty.")

        current = self.collector.get_sample(sample_id)
        gid = new_gesture_id or current.gesture_id
        now = self._utc_now()

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE dataset_samples
                SET gesture_label = ?, gesture_id = ?
                WHERE dataset_name = ? AND sample_id = ?
                """,
                (clean_label, gid, self.dataset_name, sample_id),
            )
            conn.execute(
                """
                INSERT INTO annotation_history (
                    dataset_name, sample_id, action, old_label, new_label, reason, created_at
                ) VALUES (?, ?, 'relabel', ?, ?, ?, ?)
                """,
                (
                    self.dataset_name,
                    sample_id,
                    current.gesture_label,
                    clean_label,
                    reason,
                    now,
                ),
            )

        return self.collector.get_sample(sample_id)

    def rename_label(
        self, old_label: str, new_label: str, reason: str = ""
    ) -> int:
        """Rename a gesture label across all matching samples in the dataset."""
        clean_old = old_label.strip()
        clean_new = new_label.strip()
        if not clean_old or not clean_new:
            raise ValueError("old_label and new_label cannot be empty.")

        now = self._utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE dataset_samples
                SET gesture_label = ?
                WHERE dataset_name = ? AND gesture_label = ?
                """,
                (clean_new, self.dataset_name, clean_old),
            )
            updated = cur.rowcount
            if updated > 0:
                conn.execute(
                    """
                    INSERT INTO annotation_history (
                        dataset_name, sample_id, action, old_label, new_label, reason, created_at
                    ) VALUES (?, '*', 'rename_label', ?, ?, ?, ?)
                    """,
                    (self.dataset_name, clean_old, clean_new, reason, now),
                )
        return updated

    def delete_sample(self, sample_id: str, reason: str = "") -> bool:
        """Delete an invalid or unwanted sample from index and disk."""
        try:
            current = self.collector.get_sample(sample_id)
        except DatasetError:
            return False

        now = self._utc_now()
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM dataset_samples WHERE dataset_name = ? AND sample_id = ?",
                (self.dataset_name, sample_id),
            )
            conn.execute(
                """
                INSERT INTO annotation_history (
                    dataset_name, sample_id, action, old_label, new_label, reason, created_at
                ) VALUES (?, ?, 'delete', ?, NULL, ?, ?)
                """,
                (self.dataset_name, sample_id, current.gesture_label, reason, now),
            )

        Path(current.file_path).unlink(missing_ok=True)
        return True

    def filter_samples(
        self,
        gesture_label: Optional[str] = None,
        handedness: Optional[str] = None,
        session_id: Optional[str] = None,
        gesture_type: Optional[str] = None,
    ) -> List[DatasetSampleRecord]:
        """Filter samples by label, handedness, session, or gesture type."""
        samples = self.collector.list_samples()
        return [
            s
            for s in samples
            if (gesture_label is None or s.gesture_label == gesture_label)
            and (handedness is None or s.handedness == handedness)
            and (session_id is None or s.session_id == session_id)
            and (gesture_type is None or s.gesture_type == gesture_type)
        ]

    def group_by_gesture(self) -> Dict[str, List[DatasetSampleRecord]]:
        """Group all dataset samples by gesture label."""
        grouped: Dict[str, List[DatasetSampleRecord]] = {}
        for s in self.collector.list_samples():
            grouped.setdefault(s.gesture_label, []).append(s)
        return grouped

    def preview_sample(self, sample_id: str) -> Dict[str, Any]:
        """Return metadata and array shape summary for reviewing a sample."""
        rec = self.collector.get_sample(sample_id)
        arrays = self.collector.load_sample_arrays(sample_id)
        return {
            "sample_id": rec.sample_id,
            "gesture_label": rec.gesture_label,
            "handedness": rec.handedness,
            "gesture_type": rec.gesture_type,
            "hand_mode": rec.hand_mode,
            "frame_count": rec.frame_count,
            "duration_sec": rec.duration_sec,
            "session_id": rec.session_id,
            "shapes": {k: tuple(v.shape) for k, v in arrays.items()},
        }

    def get_statistics(self, imbalance_threshold: float = 2.0) -> DatasetStatistics:
        """Compute dataset distribution and class-imbalance diagnostics."""
        samples = self.collector.list_samples()
        by_label: Dict[str, int] = {}
        by_hand: Dict[str, int] = {}
        by_type: Dict[str, int] = {}
        sessions = set()

        for s in samples:
            by_label[s.gesture_label] = by_label.get(s.gesture_label, 0) + 1
            by_hand[s.handedness] = by_hand.get(s.handedness, 0) + 1
            by_type[s.gesture_type] = by_type.get(s.gesture_type, 0) + 1
            sessions.add(s.session_id)

        warnings: List[str] = []
        ratio = 1.0
        if len(by_label) >= 2:
            min_c = min(by_label.values())
            max_c = max(by_label.values())
            ratio = round(max_c / max(min_c, 1), 2)
            if ratio > imbalance_threshold:
                warnings.append(
                    f"Class imbalance detected (max/min ratio {ratio:.2f} > {imbalance_threshold:.2f})."
                )

        return DatasetStatistics(
            total_samples=len(samples),
            counts_by_label=by_label,
            counts_by_handedness=by_hand,
            counts_by_type=by_type,
            session_count=len(sessions),
            imbalance_ratio=ratio,
            imbalance_warnings=tuple(warnings),
        )

    def validate_labels(self, gesture_manager: CustomGestureManager) -> Dict[str, Any]:
        """Check consistency between dataset labels and CustomGestureManager definitions."""
        known_names = {g.name for g in gesture_manager.list_gestures()}
        samples = self.collector.list_samples()
        unknown_labels = sorted(
            {s.gesture_label for s in samples if s.gesture_label not in known_names}
        )
        return {
            "is_consistent": len(unknown_labels) == 0,
            "unknown_labels": unknown_labels,
        }

    def get_annotation_history(self) -> List[AnnotationEvent]:
        """Return chronological annotation audit history for this dataset."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM annotation_history WHERE dataset_name = ? ORDER BY event_id ASC",
                (self.dataset_name,),
            ).fetchall()
        return [
            AnnotationEvent(
                event_id=int(r["event_id"]),
                dataset_name=r["dataset_name"],
                sample_id=r["sample_id"],
                action=r["action"],
                old_label=r["old_label"],
                new_label=r["new_label"],
                reason=r["reason"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).isoformat()
