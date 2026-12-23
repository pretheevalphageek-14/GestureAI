"""Opt-in adaptive learning and per-profile recognition threshold adaptation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class AdaptiveProfileState:
    """Stores explicit user corrections, threshold offsets, and gesture preferences."""

    profile_id: str
    opt_in_enabled: bool = False
    preferred_gestures: List[str] = field(default_factory=list)
    threshold_offsets: Dict[str, float] = field(default_factory=dict)
    correction_count: int = 0
    history: List[Dict[str, Any]] = field(default_factory=list)


class AdaptiveLearningEngine:
    """Learns conservatively from explicitly confirmed user corrections only."""

    MAX_OFFSET = 0.12
    STEP_DELTA = 0.02

    def __init__(self, storage_path: str = "datasets/adaptive_learning.json") -> None:
        self.storage_path = Path(storage_path)
        self._profiles: Dict[str, AdaptiveProfileState] = {}
        self._load()

    def _load(self) -> None:
        if not self.storage_path.exists():
            return
        try:
            raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
            for pid, pdata in raw.items():
                self._profiles[pid] = AdaptiveProfileState(
                    profile_id=pid,
                    opt_in_enabled=bool(pdata.get("opt_in_enabled", False)),
                    preferred_gestures=list(pdata.get("preferred_gestures", [])),
                    threshold_offsets=dict(pdata.get("threshold_offsets", {})),
                    correction_count=int(pdata.get("correction_count", 0)),
                    history=list(pdata.get("history", []))[-50:],
                )
        except Exception:
            self._profiles = {}

    def _save(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {pid: asdict(st) for pid, st in self._profiles.items()}
        self.storage_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def get_profile_state(self, profile_id: str) -> AdaptiveProfileState:
        if profile_id not in self._profiles:
            self._profiles[profile_id] = AdaptiveProfileState(profile_id=profile_id)
        return self._profiles[profile_id]

    def set_opt_in(self, profile_id: str, enabled: bool) -> AdaptiveProfileState:
        """Explicitly enable or disable adaptive threshold learning for a profile."""
        st = self.get_profile_state(profile_id)
        st.opt_in_enabled = bool(enabled)
        self._save()
        return st

    def set_preferred_gestures(
        self, profile_id: str, gestures: List[str]
    ) -> AdaptiveProfileState:
        st = self.get_profile_state(profile_id)
        st.preferred_gestures = [g.strip() for g in gestures if g.strip()]
        self._save()
        return st

    def record_explicit_correction(
        self,
        profile_id: str,
        predicted_gesture: str,
        corrected_gesture: str,
        consent_confirmed: bool = False,
    ) -> AdaptiveProfileState:
        """Adapt gesture threshold offsets only when user explicitly confirms feedback."""
        if not consent_confirmed:
            raise PermissionError(
                "Explicit user confirmation is required before adapting recognition thresholds."
            )
        st = self.get_profile_state(profile_id)
        if not st.opt_in_enabled:
            raise PermissionError(
                "Adaptive learning is disabled for this profile. Opt in first."
            )

        clean_pred = predicted_gesture.strip()
        clean_corr = corrected_gesture.strip()
        if not clean_corr:
            raise ValueError("corrected_gesture cannot be empty.")

        # Lower threshold slightly for missed target gesture; raise slightly for false positive
        if clean_corr != clean_pred:
            cur_corr = st.threshold_offsets.get(clean_corr, 0.0)
            st.threshold_offsets[clean_corr] = round(
                max(-self.MAX_OFFSET, cur_corr - self.STEP_DELTA), 3
            )
            if clean_pred not in ("none", "unknown", ""):
                cur_pred = st.threshold_offsets.get(clean_pred, 0.0)
                st.threshold_offsets[clean_pred] = round(
                    min(self.MAX_OFFSET, cur_pred + self.STEP_DELTA), 3
                )

        st.correction_count += 1
        st.history.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "predicted": clean_pred,
                "corrected": clean_corr,
            }
        )
        st.history = st.history[-50:]
        self._save()
        return st

    def effective_threshold(
        self, profile_id: str, gesture: str, base_threshold: float
    ) -> float:
        """Return calibrated threshold for a gesture under the given profile."""
        st = self.get_profile_state(profile_id)
        offset = st.threshold_offsets.get(gesture, 0.0)
        return round(max(0.35, min(0.95, base_threshold + offset)), 3)

    def reset_profile(self, profile_id: str) -> AdaptiveProfileState:
        self._profiles[profile_id] = AdaptiveProfileState(profile_id=profile_id)
        self._save()
        return self._profiles[profile_id]
