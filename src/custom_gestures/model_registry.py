"""Model registry, version management, activation, rollback, and safe loading."""

from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from src.custom_gestures.model_evaluator import EvaluationReport
from src.custom_gestures.model_trainer import CustomModelTrainer, TrainedModelArtifact

MODEL_COMPATIBILITY_TAG = "gestureai-phase3-v1"


class ModelRegistryError(Exception):
    """Base error for model registry and validation operations."""


@dataclass(frozen=True)
class ModelRecord:
    """Persistent registry entry for a trained custom gesture model."""

    model_id: str
    model_name: str
    version: int
    gesture_type: str
    hand_mode: str
    classes: tuple[str, ...]
    dataset_ref: str
    algorithm: str
    trained_at: str
    evaluation_metrics: Dict[str, Any]
    model_path: str
    sha256: str
    compatibility: str
    is_active: bool


class ModelRegistry:
    """Manages versioned custom models, activation, rollback, and integrity checks."""

    def __init__(
        self,
        db_path: str = "datasets/gestureai_studio.db",
        models_dir: str = "models",
    ) -> None:
        """Initialize SQLite model registry and in-memory loaded model cache."""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._loaded_cache: Dict[str, Dict[str, Any]] = {}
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
                CREATE TABLE IF NOT EXISTS model_registry (
                    model_id TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    gesture_type TEXT NOT NULL,
                    hand_mode TEXT NOT NULL,
                    classes_json TEXT NOT NULL,
                    dataset_ref TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    trained_at TEXT NOT NULL,
                    evaluation_json TEXT NOT NULL DEFAULT '{}',
                    model_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    compatibility TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0
                )
                """
            )

    def register_model(
        self,
        artifact: TrainedModelArtifact,
        dataset_ref: str,
        evaluation_report: Optional[EvaluationReport] = None,
        activate: bool = False,
    ) -> ModelRecord:
        """Register a trained model artifact in the SQLite registry."""
        eval_dict: Dict[str, Any] = {}
        if evaluation_report is not None:
            ref = evaluation_report.test_metrics or evaluation_report.val_metrics
            eval_dict = {
                "train_accuracy": evaluation_report.train_metrics.accuracy,
                "eval_accuracy": ref.accuracy if ref else None,
                "eval_f1_macro": ref.f1_macro if ref else None,
                "overfitting_detected": evaluation_report.overfitting_detected,
            }
        else:
            eval_dict = {
                "train_accuracy": artifact.train_accuracy,
                "eval_accuracy": artifact.val_accuracy,
            }

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO model_registry (
                    model_id, model_name, version, gesture_type, hand_mode,
                    classes_json, dataset_ref, algorithm, trained_at,
                    evaluation_json, model_path, sha256, compatibility, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    artifact.model_id,
                    artifact.model_name,
                    artifact.version,
                    artifact.gesture_type,
                    artifact.hand_mode,
                    json.dumps(list(artifact.classes)),
                    dataset_ref,
                    artifact.algorithm,
                    artifact.trained_at,
                    json.dumps(eval_dict),
                    artifact.model_path,
                    artifact.sha256,
                    MODEL_COMPATIBILITY_TAG,
                ),
            )

        if activate:
            return self.activate_model(artifact.model_id)
        return self.get_model(artifact.model_id)

    def register_pretrained_model(
        self,
        *,
        model_id: str,
        model_name: str,
        version: int,
        gesture_type: str,
        hand_mode: str,
        classes: List[str],
        dataset_ref: str,
        algorithm: str,
        model_path: str,
        sha256: str,
        compatibility: str,
        metadata: Dict[str, Any],
    ) -> ModelRecord:
        """Register an external/pretrained model (e.g., Sanket ISL Transformer)."""
        from datetime import datetime, timezone

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO model_registry (
                    model_id, model_name, version, gesture_type, hand_mode,
                    classes_json, dataset_ref, algorithm, trained_at,
                    evaluation_json, model_path, sha256, compatibility, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    model_id,
                    model_name,
                    version,
                    gesture_type,
                    hand_mode,
                    json.dumps(list(classes)),
                    dataset_ref,
                    algorithm,
                    datetime.now(timezone.utc).isoformat(),
                    json.dumps(metadata),
                    model_path,
                    sha256,
                    compatibility,
                ),
            )
        return self.get_model(model_id)

    def get_model(self, model_id: str) -> ModelRecord:
        """Fetch a registered model record by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_registry WHERE model_id = ?", (model_id,)
            ).fetchone()
        if row is None:
            raise ModelRegistryError(f"Model '{model_id}' not found in registry.")
        return self._row_to_record(row)

    def list_models(self, model_name: Optional[str] = None) -> List[ModelRecord]:
        """List all registered models or version history for a specific model_name."""
        with self._connect() as conn:
            if model_name is not None:
                rows = conn.execute(
                    "SELECT * FROM model_registry WHERE model_name = ? ORDER BY version DESC",
                    (model_name,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM model_registry ORDER BY trained_at DESC"
                ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def load_model(self, model_id: str) -> Dict[str, Any]:
        """Validate compatibility and SHA-256 checksum, then load model into cache."""
        if model_id in self._loaded_cache:
            return self._loaded_cache[model_id]

        rec = self.get_model(model_id)
        if rec.compatibility != MODEL_COMPATIBILITY_TAG:
            raise ModelRegistryError(
                f"Incompatible model format '{rec.compatibility}' (expected '{MODEL_COMPATIBILITY_TAG}')."
            )

        bundle = CustomModelTrainer.load_bundle(rec.model_path, expected_sha256=rec.sha256)
        self._loaded_cache[model_id] = bundle
        return bundle

    def unload_model(self, model_id: str) -> bool:
        """Unload a model from the in-memory cache."""
        return self._loaded_cache.pop(model_id, None) is not None

    def activate_model(self, model_id: str) -> ModelRecord:
        """Set a registered model as active for its (gesture_type, hand_mode) slot."""
        rec = self.get_model(model_id)
        # Validate integrity before activating
        self.load_model(model_id)

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE model_registry
                SET is_active = 0
                WHERE gesture_type = ? AND hand_mode = ?
                """,
                (rec.gesture_type, rec.hand_mode),
            )
            conn.execute(
                "UPDATE model_registry SET is_active = 1 WHERE model_id = ?",
                (model_id,),
            )
        return self.get_model(model_id)

    def deactivate_model(self, model_id: str) -> ModelRecord:
        """Deactivate and unload a registered model."""
        self.get_model(model_id)
        self.unload_model(model_id)
        with self._connect() as conn:
            conn.execute(
                "UPDATE model_registry SET is_active = 0 WHERE model_id = ?",
                (model_id,),
            )
        return self.get_model(model_id)

    def get_active_model(
        self, gesture_type: str, hand_mode: str
    ) -> Optional[ModelRecord]:
        """Return the currently active model for a (gesture_type, hand_mode) slot."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM model_registry
                WHERE gesture_type = ? AND hand_mode = ? AND is_active = 1
                LIMIT 1
                """,
                (gesture_type, hand_mode),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def rollback_model(self, model_name: str) -> ModelRecord:
        """Activate the previous version of a model by version number."""
        versions = self.list_models(model_name=model_name)
        if len(versions) < 2:
            raise ModelRegistryError(
                f"Cannot rollback '{model_name}': fewer than 2 versions exist."
            )
        active_idx = next((i for i, v in enumerate(versions) if v.is_active), 0)
        target_idx = min(active_idx + 1, len(versions) - 1)
        if target_idx == active_idx:
            target_idx = 1
        return self.activate_model(versions[target_idx].model_id)

    def rename_model(self, model_id: str, new_name: str) -> ModelRecord:
        """Rename a registered model."""
        clean = new_name.strip()
        if not clean:
            raise ValueError("new_name cannot be empty.")
        self.get_model(model_id)
        with self._connect() as conn:
            conn.execute(
                "UPDATE model_registry SET model_name = ? WHERE model_id = ?",
                (clean, model_id),
            )
        return self.get_model(model_id)

    def delete_model(self, model_id: str) -> bool:
        """Unload, delete registry entry, and remove model file from disk."""
        try:
            rec = self.get_model(model_id)
        except ModelRegistryError:
            return False

        self.unload_model(model_id)
        with self._connect() as conn:
            conn.execute("DELETE FROM model_registry WHERE model_id = ?", (model_id,))
        Path(rec.model_path).unlink(missing_ok=True)
        return True

    def export_model(self, model_id: str, output_zip_path: str) -> Path:
        """Export a registered model and its verified metadata to a zip bundle."""
        rec = self.get_model(model_id)
        src_file = Path(rec.model_path)
        if not src_file.exists():
            raise ModelRegistryError(f"Model file missing: {src_file}")

        out = Path(output_zip_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            shutil.copy2(src_file, tmp_dir / src_file.name)
            meta = {
                "model_id": rec.model_id,
                "model_name": rec.model_name,
                "version": rec.version,
                "gesture_type": rec.gesture_type,
                "hand_mode": rec.hand_mode,
                "classes": list(rec.classes),
                "dataset_ref": rec.dataset_ref,
                "algorithm": rec.algorithm,
                "trained_at": rec.trained_at,
                "evaluation_metrics": rec.evaluation_metrics,
                "model_filename": src_file.name,
                "sha256": rec.sha256,
                "compatibility": rec.compatibility,
            }
            (tmp_dir / "model_manifest.json").write_text(
                json.dumps(meta, indent=2), encoding="utf-8"
            )
            archive = shutil.make_archive(
                str(out.with_suffix("")), "zip", root_dir=tmp_dir
            )
        return Path(archive)

    def import_model(self, zip_path: str) -> ModelRecord:
        """Import a model archive after verifying manifest, compatibility, and SHA-256."""
        src = Path(zip_path)
        if not src.exists():
            raise ModelRegistryError(f"Model archive not found: {src}")

        with tempfile.TemporaryDirectory() as tmp:
            shutil.unpack_archive(str(src), tmp, "zip")
            manifest_path = Path(tmp) / "model_manifest.json"
            if not manifest_path.exists():
                raise ModelRegistryError("Untrusted or invalid archive: missing manifest.")
            meta = json.loads(manifest_path.read_text(encoding="utf-8"))

            if meta.get("compatibility") != MODEL_COMPATIBILITY_TAG:
                raise ModelRegistryError(
                    f"Incompatible model archive: {meta.get('compatibility')}"
                )
            model_file = Path(tmp) / meta["model_filename"]
            if not model_file.exists():
                raise ModelRegistryError("Model weights file missing from archive.")

            # Verify checksum BEFORE copying into models_dir
            CustomModelTrainer.load_bundle(
                str(model_file), expected_sha256=meta["sha256"]
            )
            dest = self.models_dir / model_file.name
            shutil.copy2(model_file, dest)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO model_registry (
                    model_id, model_name, version, gesture_type, hand_mode,
                    classes_json, dataset_ref, algorithm, trained_at,
                    evaluation_json, model_path, sha256, compatibility, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    meta["model_id"],
                    meta["model_name"],
                    int(meta["version"]),
                    meta["gesture_type"],
                    meta["hand_mode"],
                    json.dumps(meta["classes"]),
                    meta["dataset_ref"],
                    meta["algorithm"],
                    meta["trained_at"],
                    json.dumps(meta.get("evaluation_metrics", {})),
                    str(dest),
                    meta["sha256"],
                    meta["compatibility"],
                ),
            )
        return self.get_model(meta["model_id"])

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> ModelRecord:
        return ModelRecord(
            model_id=row["model_id"],
            model_name=row["model_name"],
            version=int(row["version"]),
            gesture_type=row["gesture_type"],
            hand_mode=row["hand_mode"],
            classes=tuple(json.loads(row["classes_json"])),
            dataset_ref=row["dataset_ref"],
            algorithm=row["algorithm"],
            trained_at=row["trained_at"],
            evaluation_metrics=json.loads(row["evaluation_json"]),
            model_path=row["model_path"],
            sha256=row["sha256"],
            compatibility=row["compatibility"],
            is_active=bool(row["is_active"]),
        )
