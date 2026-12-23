"""Reproducible ISL model training pipeline built on Phase 3 ML infrastructure."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from src.custom_gestures.model_evaluator import EvaluationReport, ModelEvaluator
from src.custom_gestures.model_registry import ModelRecord, ModelRegistry
from src.custom_gestures.model_trainer import (
    CustomModelTrainer,
    TrainedModelArtifact,
    TrainingAlgorithm,
    TrainingConfig,
)
from src.custom_gestures.preprocessing import (
    DatasetPreprocessor,
    DatasetSplit,
    PreprocessingConfig,
)
from src.isl.isl_dataset import ISLDatasetManager


@dataclass(frozen=True)
class ISLTrainingResult:
    """Complete outcome of an ISL model training and evaluation run."""

    artifact: TrainedModelArtifact
    report: EvaluationReport
    registry_record: ModelRecord
    split: DatasetSplit


class ISLModelTrainer:
    """Trains, evaluates, and versions ISL static/dynamic/dual-hand models."""

    def __init__(
        self,
        models_dir: str = "models/isl",
        db_path: str = "datasets/isl/isl_studio.db",
    ) -> None:
        self.trainer = CustomModelTrainer(models_dir=models_dir)
        self.evaluator = ModelEvaluator()
        self.registry = ModelRegistry(db_path=db_path, models_dir=models_dir)

    def train(
        self,
        dataset_manager: ISLDatasetManager,
        model_name: str,
        algorithm: TrainingAlgorithm = TrainingAlgorithm.RANDOM_FOREST,
        gesture_type: str = "static",
        hand_mode: str = "dual_hand",
        random_seed: int = 42,
        sequence_length: int = 16,
        activate: bool = True,
    ) -> ISLTrainingResult:
        """Prepare leakage-free split, train classifier, evaluate, and register."""
        samples = [
            s
            for s in dataset_manager.collector.list_samples()
            if s.gesture_type == gesture_type and s.hand_mode == hand_mode
        ]
        if not samples:
            raise ValueError(
                f"No ISL samples found for gesture_type='{gesture_type}', hand_mode='{hand_mode}'."
            )

        prep_cfg = PreprocessingConfig(
            sequence_length=sequence_length, random_seed=random_seed
        )
        split = DatasetPreprocessor(prep_cfg).prepare_dataset(
            dataset_manager.collector, samples=samples
        )
        existing_versions = self.registry.list_models(model_name=model_name)
        next_ver = (
            max((m.version for m in existing_versions), default=0) + 1
        )

        train_cfg = TrainingConfig(
            algorithm=algorithm,
            random_seed=random_seed,
            gesture_type=gesture_type,
            hand_mode=hand_mode,
        )
        artifact = self.trainer.train(
            split,
            model_name=model_name,
            config=train_cfg,
            preprocessing_config=prep_cfg,
            version=next_ver,
        )
        report = self.evaluator.evaluate(artifact, split)
        record = self.registry.register_model(
            artifact,
            dataset_ref=f"{dataset_manager.collector.dataset_name}_v{dataset_manager.get_version()}",
            evaluation_report=report,
            activate=activate,
        )
        return ISLTrainingResult(
            artifact=artifact,
            report=report,
            registry_record=record,
            split=split,
        )

    def load_verified_bundle(self, model_id: str):
        """Load a registered ISL model after verifying compatibility & SHA-256."""
        return self.registry.load_model(model_id)
