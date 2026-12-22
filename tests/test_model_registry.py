"""Unit tests for the Model Management System (ModelRegistry)."""

import tempfile
import unittest
from pathlib import Path

from src.custom_gestures import (
    CustomModelTrainer,
    ModelEvaluator,
    ModelRegistry,
    ModelRegistryError,
)
from tests.test_model_trainer import _synthetic_split


class TestModelRegistry(unittest.TestCase):
    """Tests for model registration, activation, rollback, export/import, and safety."""

    def test_register_activate_rollback_and_delete(self) -> None:
        split = _synthetic_split()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trainer = CustomModelTrainer(models_dir=str(root / "models"))
            evaluator = ModelEvaluator()
            registry = ModelRegistry(
                db_path=str(root / "studio.db"), models_dir=str(root / "models")
            )

            art1 = trainer.train(split, "StudioModel", version=1)
            rep1 = evaluator.evaluate(art1, split)
            r1 = registry.register_model(art1, "ds_v1", rep1, activate=True)
            self.assertTrue(r1.is_active)

            art2 = trainer.train(split, "StudioModel", version=2)
            r2 = registry.register_model(art2, "ds_v2", activate=True)
            self.assertTrue(r2.is_active)
            self.assertFalse(registry.get_model(r1.model_id).is_active)

            # Rollback to v1
            rolled = registry.rollback_model("StudioModel")
            self.assertEqual(rolled.model_id, r1.model_id)
            self.assertTrue(rolled.is_active)

            # Export and re-import
            zip_path = registry.export_model(r1.model_id, str(root / "export.zip"))
            self.assertTrue(registry.delete_model(r1.model_id))
            reimported = registry.import_model(str(zip_path))
            self.assertEqual(reimported.sha256, r1.sha256)

    def test_rejects_untrusted_missing_manifest_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = ModelRegistry(
                db_path=str(root / "studio.db"), models_dir=str(root / "models")
            )
            fake_zip = root / "untrusted.zip"
            fake_zip.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
            with self.assertRaises(ModelRegistryError):
                registry.import_model(str(fake_zip))


if __name__ == "__main__":
    unittest.main()
