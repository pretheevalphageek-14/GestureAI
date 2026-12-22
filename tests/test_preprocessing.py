"""Unit tests for the Dataset Preprocessing Engine."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.custom_gestures import (
    DatasetCollector,
    DatasetPreprocessor,
    PreprocessingConfig,
    RecordedFrame,
    RecordedSample,
)


def _make_sample(
    sample_id: str,
    label: str,
    session_id: str,
    n_frames: int = 5,
    dual: bool = False,
    gesture_type: str = "static",
    offset: float = 0.0,
) -> RecordedSample:
    frames = []
    for f in range(n_frames):
        pts_l = tuple((0.2 + offset + f * 0.01 + i * 0.005, 0.3, 0.0) for i in range(21))
        pts_r = (
            tuple((0.7 + offset + f * 0.01 + i * 0.005, 0.3, 0.0) for i in range(21))
            if dual
            else None
        )
        frames.append(
            RecordedFrame(
                timestamp=f * 0.05,
                left_landmarks=pts_l,
                right_landmarks=pts_r,
                hands_detected=2 if dual else 1,
                inter_hand_distance=0.5 if dual else None,
            )
        )
    cat = (
        f"{gesture_type}_dual_hand" if dual else f"{gesture_type}_single_hand"
    )
    return RecordedSample(
        sample_id=sample_id,
        gesture_id=f"g_{label}",
        gesture_name=label,
        category=cat,
        handedness="both" if dual else "left",
        session_id=session_id,
        frames=tuple(frames),
        duration_sec=n_frames * 0.05,
        is_valid=True,
    )


class TestDatasetPreprocessor(unittest.TestCase):
    """Tests for normalization, resampling, dual-hand features, and session splitting."""

    def test_normalization_is_translation_and_scale_invariant(self) -> None:
        prep = DatasetPreprocessor()
        hand = np.array([[0.2 + i * 0.01, 0.4, 0.0] for i in range(21)], dtype=np.float32)
        shifted = hand + np.array([0.3, -0.2, 0.1], dtype=np.float32)
        scaled = (hand - hand[0]) * 2.5 + hand[0]

        n1 = prep.normalize_single_hand(hand)
        n2 = prep.normalize_single_hand(shifted)
        n3 = prep.normalize_single_hand(scaled)

        np.testing.assert_allclose(n1, n2, atol=1e-5)
        np.testing.assert_allclose(n1, n3, atol=1e-5)
        np.testing.assert_allclose(n1[0], [0.0, 0.0, 0.0], atol=1e-6)

    def test_dual_hand_preserves_inter_hand_spatial_features(self) -> None:
        prep = DatasetPreprocessor()
        left = np.array([[0.2 + i * 0.005, 0.5, 0.0] for i in range(21)], dtype=np.float32)
        right = np.array([[0.8 + i * 0.005, 0.5, 0.0] for i in range(21)], dtype=np.float32)

        feat = prep.extract_frame_features(left, right, dual_hand=True)
        self.assertEqual(feat.shape, (130,))
        # Relative dx (~0.6) and distance (~0.6) are preserved at the end
        self.assertAlmostEqual(float(feat[126]), 0.6, places=3)
        self.assertAlmostEqual(float(feat[129]), 0.6, places=3)

    def test_temporal_resampling_and_session_leakage_free_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            col = DatasetCollector(
                datasets_dir=str(root / "datasets"),
                db_path=str(root / "studio.db"),
                dataset_name="prep_ds",
            )
            # 4 distinct recording sessions -> must split strictly by session
            for s_idx in range(4):
                col.add_sample(
                    _make_sample(
                        f"a_{s_idx}", "WaveA", f"ses_{s_idx}", n_frames=5 + s_idx * 3,
                        dual=True, gesture_type="dynamic", offset=0.01 * s_idx
                    )
                )
                col.add_sample(
                    _make_sample(
                        f"b_{s_idx}", "WaveB", f"ses_{s_idx}", n_frames=6 + s_idx * 2,
                        dual=True, gesture_type="dynamic", offset=0.1 + 0.01 * s_idx
                    )
                )

            prep = DatasetPreprocessor(PreprocessingConfig(sequence_length=12))
            split = prep.prepare_dataset(col)

            self.assertTrue(split.split_by_session)
            self.assertGreater(len(split.X_train), 0)
            self.assertGreater(len(split.X_val), 0)
            self.assertGreater(len(split.X_test), 0)
            # 12 frames * (130 pos + 130 vel) = 3120 features
            self.assertEqual(split.X_train.shape[1], 12 * 260)


if __name__ == "__main__":
    unittest.main()
