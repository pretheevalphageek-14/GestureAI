"""Structured dataset collection, quality validation, and backup engine."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

from src.custom_gestures.gesture_recorder import RecordedFrame, RecordedSample


class DatasetError(Exception):
    """Base exception for dataset collection and validation errors."""


class InvalidSampleError(DatasetError):
    """Raised when a sample fails structural or quality validation."""


class DuplicateSampleError(DatasetError):
    """Raised when an identical sample already exists in the dataset."""


@dataclass(frozen=True)
class DatasetSampleRecord:
    """Metadata record for a persisted sample in a dataset."""

    sample_id: str
    gesture_id: str
    gesture_label: str
    handedness: str
    gesture_type: str
    hand_mode: str
    session_id: str
    frame_count: int
    duration_sec: float
    content_hash: str
    file_path: str
    created_at: str


class DatasetCollector:
    """Persists validated gesture samples into versioned datasets with backups."""

    def __init__(
        self,
        datasets_dir: str = "datasets",
        db_path: str = "datasets/gestureai_studio.db",
        dataset_name: str = "default",
    ) -> None:
        """Initialize dataset directory, SQLite index, and version tracking."""
        self.datasets_dir = Path(datasets_dir)
        self.dataset_dir = self.datasets_dir / dataset_name
        self.samples_dir = self.dataset_dir / "samples"
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_name = dataset_name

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
                CREATE TABLE IF NOT EXISTS dataset_samples (
                    sample_id TEXT NOT NULL,
                    dataset_name TEXT NOT NULL,
                    gesture_id TEXT NOT NULL,
                    gesture_label TEXT NOT NULL,
                    handedness TEXT NOT NULL,
                    gesture_type TEXT NOT NULL,
                    hand_mode TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    frame_count INTEGER NOT NULL,
                    duration_sec REAL NOT NULL,
                    content_hash TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (dataset_name, sample_id),
                    UNIQUE(dataset_name, content_hash)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dataset_versions (
                    dataset_name TEXT PRIMARY KEY,
                    version INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO dataset_versions (dataset_name, version, updated_at)
                VALUES (?, 1, ?)
                """,
                (self.dataset_name, self._utc_now()),
            )

    def get_version(self) -> int:
        """Return current dataset version number."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT version FROM dataset_versions WHERE dataset_name = ?",
                (self.dataset_name,),
            ).fetchone()
        return int(row["version"]) if row else 1

    def add_sample(
        self, sample: RecordedSample, allow_duplicate: bool = False
    ) -> DatasetSampleRecord:
        """Validate and persist a RecordedSample into the dataset."""
        self._validate_sample(sample)
        left_arr, right_arr, ts_arr, hands_arr = self._serialize_arrays(sample.frames)
        content_hash = self._compute_hash(left_arr, right_arr)

        if not allow_duplicate and self._hash_exists(content_hash):
            raise DuplicateSampleError(
                f"Duplicate sample detected (hash={content_hash[:10]}...)."
            )

        file_path = self.samples_dir / f"{sample.sample_id}.npz"
        np.savez_compressed(
            file_path,
            left=left_arr,
            right=right_arr,
            timestamps=ts_arr,
            hands_detected=hands_arr,
        )

        gesture_type = "static" if "static" in sample.category else "dynamic"
        hand_mode = "dual_hand" if "dual" in sample.category else "single_hand"
        now = self._utc_now()

        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO dataset_samples (
                        sample_id, dataset_name, gesture_id, gesture_label,
                        handedness, gesture_type, hand_mode, session_id,
                        frame_count, duration_sec, content_hash, file_path, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sample.sample_id,
                        self.dataset_name,
                        sample.gesture_id,
                        sample.gesture_name,
                        sample.handedness,
                        gesture_type,
                        hand_mode,
                        sample.session_id,
                        len(sample.frames),
                        sample.duration_sec,
                        content_hash,
                        str(file_path),
                        now,
                    ),
                )
                conn.execute(
                    "UPDATE dataset_versions SET version = version + 1, updated_at = ? WHERE dataset_name = ?",
                    (now, self.dataset_name),
                )
        except sqlite3.IntegrityError as exc:
            file_path.unlink(missing_ok=True)
            raise DuplicateSampleError(
                f"Sample '{sample.sample_id}' or duplicate content already exists."
            ) from exc

        return self.get_sample(sample.sample_id)

    def get_sample(self, sample_id: str) -> DatasetSampleRecord:
        """Fetch metadata record for a sample ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM dataset_samples WHERE dataset_name = ? AND sample_id = ?",
                (self.dataset_name, sample_id),
            ).fetchone()
        if row is None:
            raise DatasetError(f"Sample '{sample_id}' not found in dataset '{self.dataset_name}'.")
        return self._row_to_record(row)

    def load_sample_arrays(self, sample_id: str) -> Dict[str, np.ndarray]:
        """Load the raw landmark and timestamp NumPy arrays for a sample."""
        rec = self.get_sample(sample_id)
        path = Path(rec.file_path)
        if not path.exists():
            raise DatasetError(f"Sample data file missing: {path}")
        with np.load(path) as data:
            return {k: data[k] for k in data.files}

    def list_samples(
        self, gesture_id: Optional[str] = None
    ) -> List[DatasetSampleRecord]:
        """List all samples in the dataset, optionally filtered by gesture_id."""
        with self._connect() as conn:
            if gesture_id is not None:
                rows = conn.execute(
                    "SELECT * FROM dataset_samples WHERE dataset_name = ? AND gesture_id = ? ORDER BY created_at ASC",
                    (self.dataset_name, gesture_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM dataset_samples WHERE dataset_name = ? ORDER BY created_at ASC",
                    (self.dataset_name,),
                ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def check_readiness(self, min_samples_per_gesture: int = 10) -> Dict[str, Any]:
        """Report per-gesture sample counts and flag insufficient training examples."""
        samples = self.list_samples()
        counts: Dict[str, int] = {}
        for s in samples:
            counts[s.gesture_label] = counts.get(s.gesture_label, 0) + 1

        insufficient = {
            label: count
            for label, count in counts.items()
            if count < min_samples_per_gesture
        }
        return {
            "total_samples": len(samples),
            "counts_by_label": counts,
            "insufficient_classes": insufficient,
            "is_ready": bool(counts) and len(insufficient) == 0,
        }

    def export_dataset(self, output_zip_path: str) -> Path:
        """Export dataset metadata and sample files to a portable zip archive."""
        out_path = Path(output_zip_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        manifest = {
            "dataset_name": self.dataset_name,
            "version": self.get_version(),
            "exported_at": self._utc_now(),
            "samples": [vars(s) for s in self.list_samples()],
        }
        manifest_path = self.dataset_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        base_name = str(out_path.with_suffix(""))
        archive = shutil.make_archive(base_name, "zip", root_dir=self.dataset_dir)
        return Path(archive)

    def backup_dataset(self, backup_dir: Optional[str] = None) -> Path:
        """Create a timestamped backup zip of the dataset."""
        target_dir = Path(backup_dir) if backup_dir else self.datasets_dir / "backups"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return self.export_dataset(
            str(target_dir / f"{self.dataset_name}_v{self.get_version()}_{stamp}.zip")
        )

    def import_dataset(self, zip_path: str) -> int:
        """Import samples from an exported dataset zip archive."""
        src = Path(zip_path)
        if not src.exists():
            raise DatasetError(f"Archive not found: {src}")

        import tempfile

        imported = 0
        with tempfile.TemporaryDirectory() as tmp:
            shutil.unpack_archive(str(src), tmp, "zip")
            manifest_file = Path(tmp) / "manifest.json"
            if not manifest_file.exists():
                raise DatasetError("Invalid dataset archive: missing manifest.json.")
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

            for entry in manifest.get("samples", []):
                sample_file = Path(tmp) / "samples" / f"{entry['sample_id']}.npz"
                if not sample_file.exists():
                    continue
                dest = self.samples_dir / f"{entry['sample_id']}.npz"
                shutil.copy2(sample_file, dest)
                with self._connect() as conn:
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO dataset_samples (
                            sample_id, dataset_name, gesture_id, gesture_label,
                            handedness, gesture_type, hand_mode, session_id,
                            frame_count, duration_sec, content_hash, file_path, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            entry["sample_id"],
                            self.dataset_name,
                            entry["gesture_id"],
                            entry["gesture_label"],
                            entry["handedness"],
                            entry["gesture_type"],
                            entry["hand_mode"],
                            entry["session_id"],
                            int(entry["frame_count"]),
                            float(entry["duration_sec"]),
                            entry["content_hash"],
                            str(dest),
                            entry["created_at"],
                        ),
                    )
                    if cur.rowcount > 0:
                        imported += 1
        return imported

    def delete_dataset(self) -> None:
        """Delete all samples and files for this dataset (privacy cleanup)."""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM dataset_samples WHERE dataset_name = ?", (self.dataset_name,)
            )
            conn.execute(
                "DELETE FROM dataset_versions WHERE dataset_name = ?", (self.dataset_name,)
            )
        if self.dataset_dir.exists():
            shutil.rmtree(self.dataset_dir, ignore_errors=True)

    @staticmethod
    def _validate_sample(sample: RecordedSample) -> None:
        if not sample.is_valid:
            raise InvalidSampleError(
                f"Cannot add invalid sample: {sample.rejection_reason or 'marked invalid'}"
            )
        if not sample.frames:
            raise InvalidSampleError("Sample contains zero frames.")
        if not sample.gesture_name.strip():
            raise InvalidSampleError("Sample gesture_name cannot be empty.")

        for idx, frame in enumerate(sample.frames):
            if not frame.has_left and not frame.has_right:
                raise InvalidSampleError(f"Frame {idx} has no hand landmarks.")
            for side_name, pts in (
                ("left", frame.left_landmarks),
                ("right", frame.right_landmarks),
            ):
                if pts is None:
                    continue
                if len(pts) != 21:
                    raise InvalidSampleError(
                        f"Frame {idx} {side_name} hand has {len(pts)} landmarks (expected 21)."
                    )
                arr = np.asarray(pts, dtype=np.float32)
                if not np.all(np.isfinite(arr)):
                    raise InvalidSampleError(
                        f"Frame {idx} {side_name} hand contains NaN or Inf coordinates."
                    )

    @staticmethod
    def _serialize_arrays(
        frames: Tuple[RecordedFrame, ...],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(frames)
        left = np.full((n, 21, 3), np.nan, dtype=np.float32)
        right = np.full((n, 21, 3), np.nan, dtype=np.float32)
        ts = np.zeros((n,), dtype=np.float64)
        hands = np.zeros((n,), dtype=np.int32)

        for i, f in enumerate(frames):
            ts[i] = f.timestamp
            hands[i] = f.hands_detected
            if f.left_landmarks is not None:
                left[i] = np.asarray(f.left_landmarks, dtype=np.float32)
            if f.right_landmarks is not None:
                right[i] = np.asarray(f.right_landmarks, dtype=np.float32)

        return left, right, ts, hands

    @staticmethod
    def _compute_hash(left: np.ndarray, right: np.ndarray) -> str:
        # Quantize to 4 decimal places so tiny float noise doesn't mask exact duplicates
        q_left = np.nan_to_num(np.round(left, 4), nan=-999.0).tobytes()
        q_right = np.nan_to_num(np.round(right, 4), nan=-999.0).tobytes()
        return hashlib.sha256(q_left + q_right).hexdigest()

    def _hash_exists(self, content_hash: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM dataset_samples WHERE dataset_name = ? AND content_hash = ?",
                (self.dataset_name, content_hash),
            ).fetchone()
        return row is not None

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> DatasetSampleRecord:
        return DatasetSampleRecord(
            sample_id=row["sample_id"],
            gesture_id=row["gesture_id"],
            gesture_label=row["gesture_label"],
            handedness=row["handedness"],
            gesture_type=row["gesture_type"],
            hand_mode=row["hand_mode"],
            session_id=row["session_id"],
            frame_count=int(row["frame_count"]),
            duration_sec=float(row["duration_sec"]),
            content_hash=row["content_hash"],
            file_path=row["file_path"],
            created_at=row["created_at"],
        )
