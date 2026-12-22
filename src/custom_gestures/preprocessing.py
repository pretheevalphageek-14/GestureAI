"""Dataset preprocessing, normalization, temporal resampling, and leakage-free splitting."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.custom_gestures.dataset_collector import DatasetCollector, DatasetSampleRecord

logger = logging.getLogger(__name__)

_WRIST_ID = 0
_MIDDLE_MCP_ID = 9
_PALM_IDS = (0, 1, 5, 9, 13, 17)


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration for landmark normalization and sequence resampling."""

    sequence_length: int = 16
    include_velocity: bool = True
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42


@dataclass(frozen=True)
class DatasetSplit:
    """Prepared train/val/test feature matrices and label mappings."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    label_to_index: Dict[str, int]
    index_to_label: Dict[int, str]
    split_by_session: bool


class DatasetPreprocessor:
    """Transforms raw recorded samples into normalized, leakage-free ML datasets."""

    def __init__(self, config: Optional[PreprocessingConfig] = None) -> None:
        """Initialize preprocessor with sequence and split settings."""
        self.config = config or PreprocessingConfig()
        total = self.config.train_ratio + self.config.val_ratio + self.config.test_ratio
        if abs(total - 1.0) > 1e-4:
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    def normalize_single_hand(self, landmarks: np.ndarray) -> np.ndarray:
        """Translate landmarks to wrist origin and scale by wrist->middle_mcp distance.

        Args:
            landmarks: Array of shape (21, 3). May contain NaNs if hand missing.

        Returns:
            Normalized (21, 3) float32 array (zeros if hand is missing).
        """
        if landmarks.shape != (21, 3):
            raise ValueError(f"Expected (21, 3) landmarks, got {landmarks.shape}.")
        if not np.all(np.isfinite(landmarks)):
            return np.zeros((21, 3), dtype=np.float32)

        wrist = landmarks[_WRIST_ID]
        centered = landmarks - wrist
        scale = float(np.linalg.norm(centered[_MIDDLE_MCP_ID]))
        if scale > 1e-6:
            centered = centered / scale
        return centered.astype(np.float32)

    def extract_frame_features(
        self,
        left: Optional[np.ndarray],
        right: Optional[np.ndarray],
        dual_hand: bool,
    ) -> np.ndarray:
        """Extract normalized per-frame feature vector preserving dual-hand spatial layout.

        - Single-hand mode: 63 features (21 * 3).
        - Dual-hand mode: 130 features (Left 63 + Right 63 + relative palm offset dx,dy,dz + distance).
        """
        if not dual_hand:
            # Prefer whichever hand is present; if both, prefer Left then Right
            active = (
                left
                if (left is not None and np.all(np.isfinite(left)))
                else right
            )
            if active is None or not np.all(np.isfinite(active)):
                return np.zeros((63,), dtype=np.float32)
            return self.normalize_single_hand(active).reshape(-1)

        left_norm = (
            self.normalize_single_hand(left).reshape(-1)
            if left is not None
            else np.zeros((63,), dtype=np.float32)
        )
        right_norm = (
            self.normalize_single_hand(right).reshape(-1)
            if right is not None
            else np.zeros((63,), dtype=np.float32)
        )

        # Preserve relative inter-hand spatial relationship
        rel = np.zeros((4,), dtype=np.float32)
        if (
            left is not None
            and right is not None
            and np.all(np.isfinite(left))
            and np.all(np.isfinite(right))
        ):
            l_center = left[list(_PALM_IDS)].mean(axis=0)
            r_center = right[list(_PALM_IDS)].mean(axis=0)
            diff = r_center - l_center
            dist = float(np.linalg.norm(diff))
            rel = np.array([diff[0], diff[1], diff[2], dist], dtype=np.float32)

        return np.concatenate([left_norm, right_norm, rel]).astype(np.float32)

    def resample_sequence(self, seq: np.ndarray, target_len: int) -> np.ndarray:
        """Linearly resample a (N, D) sequence to fixed (target_len, D)."""
        if seq.ndim != 2:
            raise ValueError("Sequence must be 2D (N, D).")
        n, d = seq.shape
        if n == 0:
            return np.zeros((target_len, d), dtype=np.float32)
        if n == target_len:
            return seq.astype(np.float32)
        if n == 1:
            return np.repeat(seq, target_len, axis=0).astype(np.float32)

        src_t = np.linspace(0.0, 1.0, n)
        dst_t = np.linspace(0.0, 1.0, target_len)
        out = np.empty((target_len, d), dtype=np.float32)
        for col in range(d):
            out[:, col] = np.interp(dst_t, src_t, seq[:, col])
        return out

    def featurize_arrays(
        self,
        left_seq: np.ndarray,
        right_seq: np.ndarray,
        gesture_type: str,
        hand_mode: str,
    ) -> np.ndarray:
        """Convert (N, 21, 3) Left/Right arrays into a fixed-length feature vector."""
        dual = hand_mode == "dual_hand"
        n = left_seq.shape[0]
        frame_feats = np.stack(
            [self.extract_frame_features(left_seq[i], right_seq[i], dual) for i in range(n)],
            axis=0,
        )

        if gesture_type == "static":
            return frame_feats.mean(axis=0).astype(np.float32)

        resampled = self.resample_sequence(frame_feats, self.config.sequence_length)
        if self.config.include_velocity:
            vel = np.diff(resampled, axis=0, prepend=resampled[:1])
            combined = np.concatenate([resampled, vel], axis=1)
        else:
            combined = resampled
        return combined.reshape(-1).astype(np.float32)

    def prepare_dataset(
        self,
        collector: DatasetCollector,
        samples: Optional[Sequence[DatasetSampleRecord]] = None,
    ) -> DatasetSplit:
        """Featurize all samples and split into train/val/test without session leakage."""
        records = list(samples) if samples is not None else collector.list_samples()
        if not records:
            raise ValueError("Cannot prepare dataset: zero samples found.")

        labels = sorted({r.gesture_label for r in records})
        label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
        idx_to_label = {idx: lbl for lbl, idx in label_to_idx.items()}

        features: List[np.ndarray] = []
        y_list: List[int] = []
        sessions: List[str] = []

        for rec in records:
            arrays = collector.load_sample_arrays(rec.sample_id)
            feat = self.featurize_arrays(
                arrays["left"],
                arrays["right"],
                rec.gesture_type,
                rec.hand_mode,
            )
            features.append(feat)
            y_list.append(label_to_idx[rec.gesture_label])
            sessions.append(rec.session_id)

        X = np.stack(features, axis=0).astype(np.float32)
        y = np.asarray(y_list, dtype=np.int64)

        train_idx, val_idx, test_idx, used_session_split = self._compute_split_indices(
            sessions, y
        )

        return DatasetSplit(
            X_train=X[train_idx],
            y_train=y[train_idx],
            X_val=X[val_idx],
            y_val=y[val_idx],
            X_test=X[test_idx],
            y_test=y[test_idx],
            label_to_index=label_to_idx,
            index_to_label=idx_to_label,
            split_by_session=used_session_split,
        )

    def _compute_split_indices(
        self, sessions: List[str], y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        rng = np.random.default_rng(self.config.random_seed)
        unique_sessions = sorted(set(sessions))

        if len(unique_sessions) >= 3:
            shuffled = list(unique_sessions)
            rng.shuffle(shuffled)
            n_sess = len(shuffled)
            n_train = max(1, int(round(n_sess * self.config.train_ratio)))
            n_val = max(1, int(round(n_sess * self.config.val_ratio)))
            if n_train + n_val >= n_sess:
                n_train = max(1, n_sess - 2)
                n_val = 1

            train_s = set(shuffled[:n_train])
            val_s = set(shuffled[n_train : n_train + n_val])
            test_s = set(shuffled[n_train + n_val :])

            train_idx = np.array([i for i, s in enumerate(sessions) if s in train_s], dtype=np.int64)
            val_idx = np.array([i for i, s in enumerate(sessions) if s in val_s], dtype=np.int64)
            test_idx = np.array([i for i, s in enumerate(sessions) if s in test_s], dtype=np.int64)
            return train_idx, val_idx, test_idx, True

        logger.warning(
            "Fewer than 3 recording sessions (%d); falling back to sample-level split.",
            len(unique_sessions),
        )
        indices = np.arange(len(y))
        rng.shuffle(indices)
        n = len(indices)
        n_train = max(1, int(round(n * self.config.train_ratio)))
        n_val = max(0, int(round(n * self.config.val_ratio)))
        if n >= 3 and n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1

        return (
            indices[:n_train],
            indices[n_train : n_train + n_val],
            indices[n_train + n_val :],
            False,
        )
