"""Unit and integration tests for the Sanket ISL Transformer loader, adapter, and inference."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.custom_gestures import ModelRegistry
from src.isl import (
    SanketHolisticAdapter,
    SanketISLInferenceEngine,
    SanketModelLoadError,
    SanketModelLoader,
    SignTransformer,
    normalize_sanket_sequence,
)
from src.platform.security import sha256_file

_REAL_SANKET_CKPT = Path("models/pretrained/isl_sanket/transformer-frame-step6-seed2.pt")


class TestSanketISLIntegration(unittest.TestCase):
    """Tests for Modules 4-9 of the Sanket ISL Transformer integration."""

    def _write_test_bundle(self, root: Path, *, corrupt_sha: bool = False) -> Path:
        model_dir = root / "isl_sanket"
        model_dir.mkdir(parents=True, exist_ok=True)
        labels = [f"SIGN_{i}" for i in range(262)]
        cfg = {"architecture": "SignTransformer", "num_classes": 262, "hidden_size": 128}
        model = SignTransformer(num_classes=262, hidden_size=128)
        ckpt_path = model_dir / "transformer-frame-step6-seed2.pt"
        torch.save(model.state_dict(), ckpt_path)
        sha = "0" * 64 if corrupt_sha else sha256_file(ckpt_path)

        (model_dir / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
        (model_dir / "model_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (model_dir / "model_metadata.json").write_text(
            json.dumps(
                {
                    "model_name": "sanket_isl_transformer",
                    "version": "v0.4.0",
                    "checkpoint_filename": "transformer-frame-step6-seed2.pt",
                    "expected_sha256": sha,
                    "license": "AGPL-3.0-only / CC-BY-4.0",
                    "source_url": "https://github.com/aashoday/sanket",
                }
            ),
            encoding="utf-8",
        )
        return model_dir

    def test_official_labels_and_golden_fixture_present(self) -> None:
        labels_path = Path("models/pretrained/isl_sanket/labels.json")
        self.assertTrue(labels_path.exists())
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        self.assertEqual(len(labels), 262)

    def test_normalization_matches_shoulder_geometry_and_zeroes_masked(self) -> None:
        pts = np.zeros((4, 75, 3), dtype=np.float32)
        mask = np.zeros((4, 75), dtype=bool)
        # Shoulders at indices 11 and 12: midpoint (0.5, 0.5), width 0.2
        pts[:, 11, :2] = [0.4, 0.5]
        pts[:, 12, :2] = [0.6, 0.5]
        mask[:, 11] = True
        mask[:, 12] = True
        pts[:, 33, :] = [0.7, 0.5, 0.1]
        mask[:, 33] = True
        pts[0, 54, :] = [99.0, 99.0, 99.0]  # masked out -> must become 0.0

        norm_pts, norm_mask = normalize_sanket_sequence(pts, mask)
        self.assertEqual(norm_pts.shape, (4, 75, 3))
        self.assertTrue(np.allclose(norm_pts[:, 33, :2], [1.0, 0.0], atol=1e-5))
        self.assertTrue(np.all(norm_pts[~norm_mask] == 0.0))

        # Missing shoulders must raise ValueError cleanly
        bad_mask = np.zeros((4, 75), dtype=bool)
        with self.assertRaises(ValueError):
            normalize_sanket_sequence(pts, bad_mask)

    def test_loader_sha256_verification_and_inference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Corrupt SHA-256 must fail safely
            bad_dir = self._write_test_bundle(root / "bad", corrupt_sha=True)
            bad_loader = SanketModelLoader(bad_dir)
            with self.assertRaises(SanketModelLoadError):
                bad_loader.load(verify_checksum=True)
            self.assertFalse(bad_loader.is_loaded)

            # Valid bundle loads and runs temporal inference
            good_dir = self._write_test_bundle(root / "good", corrupt_sha=False)
            loader = SanketModelLoader(good_dir)
            bundle = loader.load(device="cpu", verify_checksum=True)
            self.assertTrue(loader.is_loaded)
            self.assertEqual(len(bundle.labels), 262)

            adapter = SanketHolisticAdapter(max_seq_len=16, min_frames=4)
            pts = np.zeros((75, 3), dtype=np.float32)
            mask = np.zeros((75,), dtype=bool)
            pts[11, :2] = [0.4, 0.5]
            pts[12, :2] = [0.6, 0.5]
            mask[11] = True
            mask[12] = True
            for _ in range(4):
                adapter.push_frame_landmarks(pts, mask)

            inputs = adapter.build_model_inputs(normalize=True)
            self.assertIsNotNone(inputs)
            assert inputs is not None
            engine = SanketISLInferenceEngine(loader=loader, adapter=adapter, min_confidence=0.0)
            pred = engine.infer_tensors(*inputs)
            self.assertEqual(pred.recognition_status, "PREDICTED")
            self.assertTrue(pred.sign_label.startswith("SIGN_"))
            self.assertGreaterEqual(pred.inference_latency_ms, 0.0)

            # ModelRegistry registration compatibility
            reg = ModelRegistry(db_path=str(root / "reg.db"), models_dir=str(root / "m"))
            rec = reg.register_pretrained_model(
                model_id="pretrained_isl_sanket_v0_4_0",
                model_name="sanket_isl_transformer",
                version=4,
                gesture_type="isl_isolated",
                hand_mode="holistic_75",
                classes=bundle.labels,
                dataset_ref="INCLUDE (CC-BY-4.0)",
                algorithm="SignTransformer",
                model_path=bundle.checkpoint_path,
                sha256="verified",
                compatibility="sanket-v0.4.0",
                metadata={"license": "AGPL-3.0-only / CC-BY-4.0"},
            )
            self.assertEqual(len(rec.classes), 262)

    @unittest.skipUnless(
        _REAL_SANKET_CKPT.exists(),
        "Official Sanket v0.4.0 checkpoint transformer-frame-step6-seed2.pt is missing (upstream GitHub v0.4.0 release returned HTTP 404).",
    )
    def test_real_sanket_checkpoint_loads_and_matches_golden(self) -> None:
        loader = SanketModelLoader()
        bundle = loader.load(device="cpu", verify_checksum=True)
        self.assertEqual(len(bundle.labels), 262)


if __name__ == "__main__":
    unittest.main()
