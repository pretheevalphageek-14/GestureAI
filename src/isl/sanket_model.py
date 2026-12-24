"""Clean-room Sanket SignTransformer architecture and SHA-256-verified checkpoint loader."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch import nn

from src.platform.security import verify_sha256

NUM_POSE = 33
NUM_HAND = 21
NUM_LANDMARKS = NUM_POSE + 2 * NUM_HAND  # 75
NUM_COORDS = 3
NUM_LAYERS = 2
NUM_HEADS = 4
FEEDFORWARD_FACTOR = 4
DROPOUT = 0.1


def position_encoding(
    frames: int, size: int, device: Optional[torch.device] = None
) -> torch.Tensor:
    """Compute sinusoidal positional encoding of shape (frames, size)."""
    position = torch.arange(frames, dtype=torch.float32, device=device).unsqueeze(1)
    step = torch.arange(0, size, 2, dtype=torch.float32, device=device)
    angle = position * torch.exp(step * (-math.log(10000.0) / size))
    encoding = torch.empty(frames, size, device=device)
    encoding[:, 0::2] = torch.sin(angle)
    encoding[:, 1::2] = torch.cos(angle)
    return encoding


class SignTransformer(nn.Module):
    """Transformer encoder for isolated ISL recognition over 75-landmark sequences."""

    def __init__(self, num_classes: int = 262, hidden_size: int = 128) -> None:
        super().__init__()
        if hidden_size % NUM_HEADS != 0 or hidden_size % 2 != 0:
            raise ValueError(
                f"hidden_size must be even and divisible by {NUM_HEADS}, got {hidden_size}"
            )
        self.hidden_size = hidden_size
        self.embed = nn.Linear(NUM_LANDMARKS * NUM_COORDS + NUM_LANDMARKS, hidden_size)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                hidden_size,
                NUM_HEADS,
                dim_feedforward=FEEDFORWARD_FACTOR * hidden_size,
                dropout=DROPOUT,
                batch_first=True,
            )
            for _ in range(NUM_LAYERS)
        )
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(
        self, landmarks: torch.Tensor, mask: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass expecting (B, T, 75, 3) float32, (B, T, 75) bool, (B,) int64."""
        frames = landmarks.shape[1]
        lengths = lengths.to(landmarks.device)
        real = torch.arange(frames, device=landmarks.device) < lengths.unsqueeze(1)
        keep = real.unsqueeze(2).to(landmarks.dtype)

        features = torch.cat([landmarks.flatten(start_dim=2), mask.to(landmarks.dtype)], dim=2)
        position = position_encoding(frames, self.hidden_size, landmarks.device)
        hidden = (self.embed(features) + position) * keep
        for layer in self.layers:
            hidden = layer(hidden, src_key_padding_mask=~real) * keep

        pooled = hidden.sum(dim=1) / lengths.unsqueeze(1).to(hidden.dtype)
        return self.head(pooled)


class SanketModelLoadError(Exception):
    """Raised when the Sanket checkpoint fails verification or architecture checks."""


@dataclass
class SanketModelBundle:
    """Loaded and verified Sanket SignTransformer bundle."""

    model: SignTransformer
    labels: List[str]
    config: Dict[str, Any]
    metadata: Dict[str, Any]
    device: str
    checkpoint_path: str


class SanketModelLoader:
    """Loads and validates the official Sanket ISL Transformer checkpoint safely."""

    DEFAULT_DIR = Path("models/pretrained/isl_sanket")

    def __init__(self, model_dir: Optional[Path | str] = None) -> None:
        self.model_dir = Path(model_dir) if model_dir else self.DEFAULT_DIR
        self._bundle: Optional[SanketModelBundle] = None
        self.last_error: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._bundle is not None

    def get_status(self) -> Dict[str, Any]:
        meta_path = self.model_dir / "model_metadata.json"
        meta: Dict[str, Any] = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        ckpt_name = meta.get("checkpoint_filename", "transformer-frame-step6-seed2.pt")
        ckpt_exists = (self.model_dir / ckpt_name).exists()

        if self._bundle is not None:
            status = "LOADED"
        elif not ckpt_exists:
            status = "CHECKPOINT_MISSING"
        elif self.last_error:
            status = "ERROR"
        else:
            status = "UNLOADED"

        return {
            "status": status,
            "loaded": self.is_loaded,
            "model_name": meta.get("model_name", "sanket_isl_transformer"),
            "version": meta.get("version", "v0.4.0"),
            "checkpoint_present": ckpt_exists,
            "checkpoint_path": str(self.model_dir / ckpt_name),
            "expected_sha256": meta.get("expected_sha256"),
            "device": self._bundle.device if self._bundle else None,
            "num_classes": len(self._bundle.labels) if self._bundle else 262,
            "last_error": self.last_error,
        }

    def load(
        self,
        *,
        device: Optional[str] = None,
        verify_checksum: bool = True,
    ) -> SanketModelBundle:
        """Verify SHA-256, load SignTransformer weights, and validate architecture."""
        try:
            labels_path = self.model_dir / "labels.json"
            cfg_path = self.model_dir / "model_config.json"
            meta_path = self.model_dir / "model_metadata.json"

            for req in (labels_path, cfg_path, meta_path):
                if not req.exists():
                    raise SanketModelLoadError(f"Missing required model file: {req}")

            labels: List[str] = json.loads(labels_path.read_text(encoding="utf-8"))
            cfg: Dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
            meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))

            ckpt_path = self.model_dir / meta.get(
                "checkpoint_filename", "transformer-frame-step6-seed2.pt"
            )
            if not ckpt_path.exists():
                raise SanketModelLoadError(
                    f"Pretrained checkpoint not found at {ckpt_path}. "
                    "Upstream v0.4.0 GitHub release returned HTTP 404; place verified checkpoint there."
                )

            expected_sha = str(meta.get("expected_sha256", "")).strip()
            if verify_checksum:
                if not expected_sha:
                    raise SanketModelLoadError("Metadata missing expected_sha256.")
                if not verify_sha256(ckpt_path, expected_sha):
                    raise SanketModelLoadError(
                        f"Checkpoint SHA-256 mismatch for {ckpt_path}. Refusing to load unverified weights."
                    )

            num_classes = int(cfg.get("num_classes", len(labels)))
            if num_classes != len(labels):
                raise SanketModelLoadError(
                    f"Label count ({len(labels)}) does not match config num_classes ({num_classes})."
                )

            target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            model = SignTransformer(
                num_classes=num_classes,
                hidden_size=int(cfg.get("hidden_size", 128)),
            )

            raw_ckpt = torch.load(ckpt_path, map_location=target_device, weights_only=True)
            if isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt:
                state_dict = raw_ckpt["model_state_dict"]
            elif isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt:
                state_dict = raw_ckpt["state_dict"]
            elif isinstance(raw_ckpt, dict):
                state_dict = raw_ckpt
            else:
                raise SanketModelLoadError("Unsupported checkpoint payload format.")

            model.load_state_dict(state_dict, strict=True)
            model.to(target_device)
            model.eval()

            self._bundle = SanketModelBundle(
                model=model,
                labels=labels,
                config=cfg,
                metadata=meta,
                device=target_device,
                checkpoint_path=str(ckpt_path),
            )
            self.last_error = None
            return self._bundle
        except Exception as exc:
            self._bundle = None
            self.last_error = str(exc)
            raise SanketModelLoadError(str(exc)) from exc

    def unload(self) -> None:
        self._bundle = None

    @property
    def bundle(self) -> Optional[SanketModelBundle]:
        return self._bundle
