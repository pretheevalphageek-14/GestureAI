"""Custom ISL sign dataset collection, labeling, and versioning."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.custom_gestures.dataset_collector import (
    DatasetCollector,
    DatasetSampleRecord,
)
from src.custom_gestures.dataset_labeler import DatasetLabeler, DatasetStatistics
from src.custom_gestures.gesture_manager import (
    CustomGestureDefinition,
    GestureCategory,
    HandednessRequirement,
)
from src.custom_gestures.gesture_recorder import (
    GestureRecorder,
    RecordedSample,
    RecordingConfig,
)
from src.isl.isl_architecture import SignDefinition, SignHandMode, SignMotionType


class ISLDatasetManager:
    """Manages local ISL sign recordings, labels, versions, and export/import."""

    def __init__(
        self,
        datasets_dir: str = "datasets/isl",
        db_path: str = "datasets/isl/isl_studio.db",
        dataset_name: str = "isl_vocab",
    ) -> None:
        self.collector = DatasetCollector(
            datasets_dir=datasets_dir,
            db_path=db_path,
            dataset_name=dataset_name,
        )
        self.labeler = DatasetLabeler(self.collector)

    def create_recorder(
        self,
        sign: SignDefinition,
        config: Optional[RecordingConfig] = None,
        session_id: Optional[str] = None,
    ) -> GestureRecorder:
        """Create a Phase 3 GestureRecorder configured for an ISL SignDefinition."""
        if sign.hand_mode == SignHandMode.DUAL_HAND:
            cat = (
                GestureCategory.DYNAMIC_DUAL_HAND
                if sign.motion_type == SignMotionType.DYNAMIC
                else GestureCategory.STATIC_DUAL_HAND
            )
            handedness = HandednessRequirement.BOTH
        else:
            cat = (
                GestureCategory.DYNAMIC_SINGLE_HAND
                if sign.motion_type == SignMotionType.DYNAMIC
                else GestureCategory.STATIC_SINGLE_HAND
            )
            handedness = HandednessRequirement.EITHER

        gesture_def = CustomGestureDefinition(
            gesture_id=sign.sign_id,
            name=sign.label,
            description=sign.description,
            category=cat,
            handedness=handedness,
            created_at="",
            updated_at="",
        )
        return GestureRecorder(gesture_def, config=config, session_id=session_id)

    def save_sample(self, sample: RecordedSample) -> DatasetSampleRecord:
        """Validate and persist a recorded ISL sample."""
        return self.collector.add_sample(sample)

    def review_samples(
        self, sign_label: Optional[str] = None
    ) -> List[DatasetSampleRecord]:
        return self.labeler.filter_samples(gesture_label=sign_label)

    def relabel_sample(self, sample_id: str, new_label: str, reason: str = "") -> DatasetSampleRecord:
        return self.labeler.relabel_sample(sample_id, new_label, reason=reason)

    def delete_sample(self, sample_id: str, reason: str = "") -> bool:
        return self.labeler.delete_sample(sample_id, reason=reason)

    def get_statistics(self) -> DatasetStatistics:
        return self.labeler.get_statistics()

    def get_version(self) -> int:
        return self.collector.get_version()

    def export_dataset(self, output_zip_path: str) -> str:
        return str(self.collector.export_dataset(output_zip_path))

    def import_dataset(self, zip_path: str) -> int:
        return self.collector.import_dataset(zip_path)

    def check_readiness(self, min_samples_per_sign: int = 5) -> Dict[str, Any]:
        return self.collector.check_readiness(min_samples_per_sign)
