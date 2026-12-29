"""Centralized backend state service for the GestureAI Command Center."""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

from config.settings import AppConfig, DEFAULT_CONFIG, build_runtime_config
from src.custom_gestures import (
    CustomGestureManager,
    CustomModelTrainer,
    DatasetCollector,
    DatasetLabeler,
    DatasetPreprocessor,
    ModelEvaluator,
    ModelRegistry,
    PreprocessingConfig,
    TrainingAlgorithm,
    TrainingConfig,
)
from src.dashboard.live_runner import LiveVisionRunner
from src.gesture_os import GestureOSEngine
from src.intelligence import (
    AdaptiveLearningEngine,
    GestureAutomationEngine,
    benchmark_dict,
)
from src.isl import (
    ISLTranslationPipeline,
    ISLTTSController,
    NullTTSBackend,
    SINGLE_HAND_STATIC_LETTERS,
    SanketISLInferenceEngine,
    SanketModelLoadError,
    SanketModelLoader,
    WindowsSAPIBackend,
)
from src.isl.isl_vision_model import ISLVisionModel
from src.isl.live_captions import LiveCaptionsController
from src.isl.practice_mode import ISLPracticeController
from src.platform import (
    UpdateChecker,
    configure_production_logging,
    create_backup_archive,
    ensure_db_health,
    export_diagnostic_bundle,
    get_runtime_paths,
    probe_system_capabilities,
    restore_backup_archive,
    validate_backup_archive,
)
from src.platform.auto_lock import AutoLockController
from src.platform.system_monitor import SystemMonitor
from src.voice import ClapDetector, VoskVoiceAssistant


@dataclass(frozen=True)
class NotificationItem:
    """Real system notification entry."""

    id: str
    level: str  # "info", "success", "warning", "error"
    title: str
    message: str
    timestamp: str


class CommandCenterService:
    """Coordinates real Phases 1-5 services for the Phase 6 Command Center API."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or build_runtime_config()
        self._runtime_paths = get_runtime_paths()
        self._log_file = configure_production_logging(self._runtime_paths.logs_dir)
        ensure_db_health(self.config.studio.db_path)
        ensure_db_health(self.config.isl.db_path)
        self.gesture_manager = CustomGestureManager(db_path=self.config.studio.db_path)
        self.dataset_collector = DatasetCollector(
            datasets_dir=self.config.studio.datasets_dir,
            db_path=self.config.studio.db_path,
        )
        self.dataset_labeler = DatasetLabeler(self.dataset_collector)
        self.model_registry = ModelRegistry(
            db_path=self.config.studio.db_path, models_dir=self.config.studio.models_dir
        )
        self.gesture_os = GestureOSEngine(config=self.config.gesture_os)
        self.isl_pipeline = ISLTranslationPipeline(
            config=self.config.isl,
            tts=ISLTTSController(
                backend=WindowsSAPIBackend() if os.name == "nt" else NullTTSBackend()
            ),
        )
        self.isl_prediction_history: Deque[Dict[str, Any]] = deque(maxlen=25)
        self.isl_last_detected_hand: str = "none"
        self.isl_live_sign: str = "none"
        self.isl_live_confidence: float = 0.0
        self.isl_live_category: Optional[str] = None
        self.sanket_loader = SanketModelLoader(
            model_dir=self._runtime_paths.bundle_root / "models" / "pretrained" / "isl_sanket"
        )
        self.sanket_engine = SanketISLInferenceEngine(self.sanket_loader)
        self.isl_vision_model = ISLVisionModel(
            model_dir=self._runtime_paths.bundle_root / "models" / "pretrained" / "isl"
        )
        self.isl_vision_last_prediction = None
        self.isl_practice = ISLPracticeController(self.isl_vision_model)
        self.live_captions = LiveCaptionsController(
            translator=self.isl_pipeline.translator,
            sentence_builder=self.isl_pipeline.sentence_builder,
            tts=self.isl_pipeline.tts,
        )
        self.auto_lock = AutoLockController(self.gesture_os.dispatcher)
        self.holo_state: str = "asleep"  # "asleep", "booting", "awake"
        self.holo_boot_until: float = 0.0
        self.clap_detector = ClapDetector(on_double_clap=self.trigger_holo_wake)
        self.voice_assistant = VoskVoiceAssistant(
            tts=self.isl_pipeline.tts,
            is_awake_fn=lambda: self.get_holodesk_state_raw() == "awake",
        )
        self.system_monitor = SystemMonitor(tts=self.isl_pipeline.tts)
        self.last_os_report: Optional[Dict[str, Any]] = None
        self.os_last_error: Optional[str] = None

        self.camera_status: str = "STOPPED"
        self.camera_error: Optional[str] = None
        self.active_mode: str = "recognition"
        self.fps: float = 0.0
        self.latency_ms: float = 0.0
        self.hands_detected: int = 0
        self.current_gesture: str = "none"
        self.left_hand: Dict[str, Any] = {
            "detected": False,
            "hand": "Left",
            "gesture": "none",
            "gesture_type": "none",
            "static_gesture": "none",
            "dynamic_gesture": "none",
            "confidence": 0.0,
            "finger_count": 0,
            "palm_facing": "unknown",
        }
        self.right_hand: Dict[str, Any] = {
            "detected": False,
            "hand": "Right",
            "gesture": "none",
            "gesture_type": "none",
            "static_gesture": "none",
            "dynamic_gesture": "none",
            "confidence": 0.0,
            "finger_count": 0,
            "palm_facing": "unknown",
        }
        self.combined_gesture: Dict[str, Any] = {
            "name": "none",
            "detected": False,
            "confidence": 0.0,
        }
        self.performance_history: Deque[Dict[str, Any]] = deque(maxlen=30)
        self.total_recognitions: int = 0
        self.gesture_counts: Dict[str, int] = {}

        self.notifications: Deque[NotificationItem] = deque(maxlen=100)
        self.live_runner = LiveVisionRunner(self)
        self.training_status: Dict[str, Any] = {
            "status": "idle",
            "progress": 0.0,
            "message": "Ready to train",
            "logs": [],
            "model_id": None,
        }
        self._profiles_path = Path(self.config.studio.db_path).parent / "profiles.json"
        self._profiles: List[Dict[str, Any]] = []
        self._active_profile_id: str = "prof_default"
        self._load_profiles()

        self.adaptive_learning = AdaptiveLearningEngine(
            storage_path=str(Path(self.config.studio.db_path).parent / "adaptive_learning.json")
        )
        self.automation = GestureAutomationEngine()
        self.automation.register_callback(
            "notify", lambda msg: self.add_notification("info", "Automation Triggered", msg or "Workflow executed")
        )
        self.automation.register_callback(
            "switch_mode", lambda m: self.set_active_mode(m) if m in self.VALID_MODES else None
        )
        self.automation.register_callback(
            "isl_confirm_speak", lambda _: self.isl_pipeline.confirm_and_speak()
        )
        self.automation.register_callback(
            "gesture_os_disable", lambda _: self.gesture_os.safety.master_disable()
        )
        self.last_benchmark: Optional[Dict[str, Any]] = None
        self.two_hand_insight: Dict[str, Any] = {
            "both_present": False,
            "relative_layout": "single_or_none",
            "motion_relation": "none",
            "contextual_shortcut": None,
        }
        self.last_conflicts: List[Dict[str, Any]] = []
        self._hands_lock = threading.Lock()
        self._hands_seq: int = 0
        self._hands_subscribers: Set[Tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = set()
        self._latest_hands_snapshot: Dict[str, Any] = {
            "sequence": 0,
            "timestamp": time.time(),
            "tracking_status": "STOPPED",
            "frame_width": self.config.camera.width,
            "frame_height": self.config.camera.height,
            "mirrored": self.config.camera.mirror,
            "left_hand": None,
            "right_hand": None,
            "hands": [],
            "gesture": "none",
            "emergency_stopped": False,
        }
        self.add_notification(
            "info",
            "Command Center Ready",
            f"GestureAI {self.config.version} initialized. Camera idle.",
        )

    VALID_MODES = ("recognition", "studio", "isl", "gesture_os", "holo_desk")

    def set_active_mode(self, mode: str) -> Dict[str, str]:
        """Switch active Command Center mode and log a real activity entry."""
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Must be one of {self.VALID_MODES}.")
        prev = self.active_mode
        self.active_mode = mode
        if mode == "holo_desk":
            self.gesture_os.cursor_control_enabled = False
        elif prev == "holo_desk":
            self.gesture_os.cursor_control_enabled = True
        self.add_notification("info", "Mode Changed", f"Active recognition mode set to '{mode}'.")
        return {"active_mode": self.active_mode}

    def register_hands_subscriber(
        self, loop: asyncio.AbstractEventLoop
    ) -> asyncio.Queue:
        """Register a bounded latest-state queue (maxsize=1) for a /ws/hands client."""
        q: asyncio.Queue = asyncio.Queue(maxsize=1)
        with self._hands_lock:
            self._hands_subscribers.add((loop, q))
        return q

    def unregister_hands_subscriber(
        self, loop: asyncio.AbstractEventLoop, q: asyncio.Queue
    ) -> None:
        with self._hands_lock:
            self._hands_subscribers.discard((loop, q))

    def get_latest_hands_snapshot(self) -> Dict[str, Any]:
        with self._hands_lock:
            return dict(self._latest_hands_snapshot)

    @staticmethod
    def _serialize_tracked_hand(
        hand: Any, gesture: str = "none", pinch_threshold: float = 0.28
    ) -> Dict[str, Any]:
        lms = []
        for pt in hand.landmarks:
            lms.append(
                {
                    "x": round(max(0.0, min(1.0, float(pt.x))), 5),
                    "y": round(max(0.0, min(1.0, float(pt.y))), 5),
                    "z": round(float(pt.z), 5),
                }
            )
        thumb = lms[4]
        index_tip = lms[8]
        wrist = lms[0]
        mcp = lms[9]
        palm = math.hypot(mcp["x"] - wrist["x"], mcp["y"] - wrist["y"]) or 1e-6
        pinch_dist = math.hypot(thumb["x"] - index_tip["x"], thumb["y"] - index_tip["y"]) / palm
        is_pinch = bool(gesture == "pinch" or pinch_dist <= pinch_threshold)
        return {
            "detected": True,
            "handedness": hand.handedness,
            "confidence": round(max(0.0, min(1.0, float(hand.confidence))), 4),
            "gesture": gesture,
            "pinch": is_pinch,
            "pinch_distance": round(float(pinch_dist), 4),
            "index_tip": index_tip,
            "landmarks": lms,
        }

    @staticmethod
    def _push_latest_nonblocking(q: asyncio.Queue, payload: Dict[str, Any]) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(payload)
        except asyncio.QueueFull:
            pass

    def publish_hands_frame(
        self,
        tracked_frame: Any,
        *,
        timestamp: float,
        tracking_status: str,
        frame_width: int,
        frame_height: int,
        left_gesture: str = "none",
        right_gesture: str = "none",
        primary_gesture: str = "none",
    ) -> Dict[str, Any]:
        """Publish latest dual-hand tracking state without blocking camera processing."""
        left_payload = None
        right_payload = None
        hands_list: List[Dict[str, Any]] = []

        if tracked_frame is not None and getattr(tracked_frame, "hands", None):
            pinch_thr = self.gesture_os.click.config.pinch_threshold
            for h in tracked_frame.hands:
                g = left_gesture if h.handedness == "Left" else right_gesture
                serialized = self._serialize_tracked_hand(
                    h, gesture=g, pinch_threshold=pinch_thr
                )
                hands_list.append(serialized)
                if h.handedness == "Left":
                    left_payload = serialized
                elif h.handedness == "Right":
                    right_payload = serialized

        with self._hands_lock:
            self._hands_seq += 1
            snapshot: Dict[str, Any] = {
                "sequence": self._hands_seq,
                "timestamp": float(timestamp),
                "tracking_status": tracking_status,
                "frame_width": int(frame_width),
                "frame_height": int(frame_height),
                "mirrored": bool(self.config.camera.mirror),
                "left_hand": left_payload,
                "right_hand": right_payload,
                "hands": hands_list,
                "gesture": primary_gesture,
                "emergency_stopped": self.gesture_os.dispatcher.state.value == "emergency_stopped",
            }
            self._latest_hands_snapshot = snapshot
            subs = list(self._hands_subscribers)

        for loop, q in subs:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(self._push_latest_nonblocking, q, snapshot)
            except RuntimeError:
                pass
        return snapshot

    def record_telemetry(
        self,
        *,
        fps: float,
        latency_ms: float,
        hands_detected: int,
        current_gesture: Optional[str] = None,
        left_hand: Optional[Dict[str, Any]] = None,
        right_hand: Optional[Dict[str, Any]] = None,
        combined_gesture: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record genuine runtime telemetry into live state and bounded history."""
        self.fps = float(fps)
        self.latency_ms = float(latency_ms)
        self.hands_detected = int(hands_detected)
        if current_gesture is not None:
            self.current_gesture = current_gesture
            if current_gesture not in ("none", "unknown", "paused", ""):
                self.total_recognitions += 1
                self.gesture_counts[current_gesture] = (
                    self.gesture_counts.get(current_gesture, 0) + 1
                )
        if left_hand is not None:
            self.left_hand = left_hand
        if right_hand is not None:
            self.right_hand = right_hand
        if combined_gesture is not None:
            self.combined_gesture = combined_gesture
        self.performance_history.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "fps": round(self.fps, 1),
                "latency_ms": round(self.latency_ms, 2),
                "hands_detected": self.hands_detected,
            }
        )

    def add_notification(self, level: str, title: str, message: str) -> NotificationItem:
        item = NotificationItem(
            id=f"ntf_{uuid.uuid4().hex[:8]}",
            level=level,
            title=title,
            message=message,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        self.notifications.appendleft(item)
        return item

    def get_status(self) -> Dict[str, Any]:
        """Return genuine live status across all Phases 1-5 subsystems."""
        custom_gestures = self.gesture_manager.list_gestures()
        models = self.model_registry.list_models()
        active_models = [m for m in models if m.is_active]

        return {
            "app_name": self.config.app_name,
            "version": self.config.version,
            "camera_status": self.camera_status,
            "camera_error": self.camera_error,
            "camera_index": self.live_runner.camera_index,
            "live_paused": self.live_runner.is_paused,
            "active_mode": self.active_mode,
            "hands_detected": self.hands_detected,
            "current_gesture": self.current_gesture,
            "left_hand": dict(self.left_hand),
            "right_hand": dict(self.right_hand),
            "combined_gesture": dict(self.combined_gesture),
            "fps": round(self.fps, 1),
            "latency_ms": round(self.latency_ms, 2),
            "performance_history": list(self.performance_history),
            "gesture_os": {
                "state": self.gesture_os.dispatcher.state.value,
                "registered_actions": len(self.gesture_os.dispatcher.registry.list_actions()),
                "active_mappings": len(self.gesture_os.dispatcher.list_mappings()),
            },
            "isl": {
                "enabled": self.isl_pipeline.enabled,
                "registered_signs": len(self.isl_pipeline.engine.registry.list_signs()),
                "current_sign": (
                    self.isl_pipeline.last_result.label
                    if self.isl_pipeline.last_result
                    else "none"
                ),
            },
            "studio": {
                "custom_gestures_count": len(custom_gestures),
                "models_count": len(models),
                "active_models_count": len(active_models),
                "active_model_name": active_models[0].model_name if active_models else None,
            },
        }

    def list_notifications(self) -> List[Dict[str, Any]]:
        return [asdict(n) for n in self.notifications]

    def clear_notifications(self) -> None:
        self.notifications.clear()

    def trigger_emergency_stop(self, reason: str = "Command Center E-Stop") -> Dict[str, Any]:
        self.gesture_os.safety.trigger_emergency_stop(reason)
        self.add_notification("warning", "Emergency Stop", reason)
        return {"state": self.gesture_os.dispatcher.state.value, "reason": reason}

    def train_custom_model(
        self,
        *,
        model_name: str,
        algorithm: str = "random_forest",
        gesture_type: str = "static",
        hand_mode: str = "single_hand",
        n_estimators: int = 120,
        svm_c: float = 2.0,
        knn_neighbors: int = 3,
        random_seed: int = 42,
        activate: bool = True,
    ) -> Dict[str, Any]:
        """Train, evaluate, and register a custom gesture model from collected samples."""
        logs: List[str] = []
        self.training_status = {
            "status": "running",
            "progress": 0.05,
            "message": f"Preparing {gesture_type} ({hand_mode}) dataset...",
            "logs": logs,
            "model_id": None,
        }

        def _log(msg: str, progress: float) -> None:
            logs.append(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {msg}")
            self.training_status = {
                "status": "running",
                "progress": round(progress, 2),
                "message": msg,
                "logs": list(logs),
                "model_id": None,
            }

        try:
            algo_enum = TrainingAlgorithm(algorithm)
            all_samples = self.dataset_collector.list_samples()
            matching = [
                s
                for s in all_samples
                if s.gesture_type == gesture_type and s.hand_mode == hand_mode
            ]
            if not matching:
                raise ValueError(
                    f"No samples found for {gesture_type} ({hand_mode}). Record samples first."
                )
            distinct_labels = {s.gesture_label for s in matching}
            if len(distinct_labels) < 2:
                raise ValueError(
                    f"At least 2 distinct gesture classes are required to train (found {len(distinct_labels)})."
                )

            _log(f"Loaded {len(matching)} sample(s) across {len(distinct_labels)} class(es).", 0.2)
            preprocessor = DatasetPreprocessor(PreprocessingConfig(random_seed=random_seed))
            split = preprocessor.prepare_dataset(self.dataset_collector, samples=matching)
            _log(
                f"Prepared split: train={len(split.y_train)}, val={len(split.y_val)}, test={len(split.y_test)}.",
                0.45,
            )

            existing = self.model_registry.list_models(model_name=model_name)
            next_version = (max((m.version for m in existing), default=0)) + 1

            trainer = CustomModelTrainer(models_dir=self.config.studio.models_dir)
            train_cfg = TrainingConfig(
                algorithm=algo_enum,
                random_seed=random_seed,
                n_estimators=n_estimators,
                svm_c=svm_c,
                knn_neighbors=knn_neighbors,
                gesture_type=gesture_type,
                hand_mode=hand_mode,
            )
            artifact = trainer.train(
                split=split,
                model_name=model_name,
                config=train_cfg,
                version=next_version,
                progress_callback=lambda m, p: _log(m, 0.45 + p * 0.35),
            )
            _log("Evaluating trained model on train/val/test splits...", 0.85)
            evaluator = ModelEvaluator()
            report = evaluator.evaluate(artifact, split)

            record = self.model_registry.register_model(
                artifact=artifact,
                dataset_ref=self.dataset_collector.dataset_name,
                evaluation_report=report,
                activate=activate,
            )
            _log(f"Registered model '{record.model_name}' v{record.version} ({record.model_id}).", 1.0)
            self.training_status = {
                "status": "completed",
                "progress": 1.0,
                "message": f"Trained '{record.model_name}' v{record.version}",
                "logs": list(logs),
                "model_id": record.model_id,
            }
            self.add_notification(
                "success",
                "Model Training Complete",
                f"'{record.model_name}' v{record.version} ({record.algorithm}) registered.",
            )
            return {"model": asdict(record), "evaluation": report.to_dict()}
        except Exception as exc:
            logs.append(f"[ERROR] {exc}")
            self.training_status = {
                "status": "failed",
                "progress": 0.0,
                "message": str(exc),
                "logs": list(logs),
                "model_id": None,
            }
            self.add_notification("error", "Model Training Failed", str(exc))
            raise

    # --- Module 6: ISL Workspace State & Actions ---

    def record_isl_prediction(
        self,
        *,
        label: str,
        confidence: float,
        hands_detected: int,
        detected_hand: str,
        category: Optional[str] = None,
    ) -> None:
        self.isl_last_detected_hand = detected_hand
        if hands_detected == 0:
            self.isl_live_sign = "none"
            self.isl_live_confidence = 0.0
            self.isl_live_category = None
            return
        if label in ("none", "unknown", "paused"):
            return
        self.isl_live_sign = label
        self.isl_live_confidence = round(float(confidence), 3)
        self.isl_live_category = category
        entry = {
            "label": label,
            "confidence": round(float(confidence), 3),
            "hands_detected": hands_detected,
            "detected_hand": detected_hand,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if (
            not self.isl_prediction_history
            or self.isl_prediction_history[0]["label"] != label
        ):
            self.isl_prediction_history.appendleft(entry)

    def get_isl_state(self) -> Dict[str, Any]:
        s_state = self.isl_pipeline.sentence_builder.get_state()
        last = self.isl_pipeline.last_result
        signs = self.isl_pipeline.engine.registry.list_signs()
        trained_loaded = (
            self.isl_pipeline.alphabet._dual_static_bundle is not None
            or self.isl_pipeline.alphabet._single_static_bundle is not None
        )
        live_sign = (
            self.isl_live_sign
            if self.isl_live_sign != "none"
            else (last.label if last else "none")
        )
        live_conf = (
            self.isl_live_confidence
            if self.isl_live_sign != "none"
            else (round(float(last.confidence), 3) if last else 0.0)
        )
        live_cat = (
            self.isl_live_category
            if self.isl_live_sign != "none"
            else (last.category.value if (last and last.category) else None)
        )
        return {
            "enabled": self.isl_pipeline.enabled,
            "auto_speak": self.isl_pipeline.auto_speak_on_confirm,
            "current_sign": live_sign,
            "confidence": live_conf,
            "category": live_cat,
            "is_unknown": live_sign in ("none", "unknown", "paused"),
            "detected_hand": self.isl_last_detected_hand,
            "recognized_text": self.isl_pipeline.translator.get_text(),
            "sentence_preview": s_state.preview,
            "confirmed_sentences": list(s_state.confirmed_sentences),
            "prediction_history": list(self.isl_prediction_history),
            "supported_geometric_letters": list(SINGLE_HAND_STATIC_LETTERS),
            "trained_models_loaded": (
                trained_loaded or self.sanket_loader.is_loaded or self.isl_vision_model.is_loaded
            ),
            "sanket": {
                **self.sanket_loader.get_status(),
                "last_prediction": (
                    self.sanket_engine.last_prediction.to_dict()
                    if self.sanket_engine.last_prediction
                    else None
                ),
            },
            "isl_vision": {
                **self.isl_vision_model.get_status(),
                "last_prediction": (
                    self.isl_vision_last_prediction.to_dict()
                    if getattr(self, "isl_vision_last_prediction", None)
                    else None
                ),
            },
            "vocabulary": [
                {
                    "label": s.label,
                    "category": s.category.value,
                    "motion_type": s.motion_type.value,
                    "hand_mode": s.hand_mode.value,
                }
                for s in signs
            ],
        }

    def perform_isl_action(self, action: str) -> Dict[str, Any]:
        if action == "space":
            self.isl_pipeline.translator.insert_space()
        elif action in ("backspace", "delete_last"):
            self.isl_pipeline.translator.backspace()
        elif action == "clear":
            self.isl_pipeline.sentence_builder.clear_all()
            self.isl_prediction_history.clear()
        elif action == "confirm_letter":
            last = self.isl_pipeline.last_result
            if last and last.detected and not last.is_unknown:
                from src.isl.isl_architecture import SignCategory

                is_char = last.category in (SignCategory.ALPHABET, SignCategory.NUMBER)
                self.isl_pipeline.translator.append_token(last.label, is_char=is_char)
        elif action == "toggle_enabled":
            self.isl_pipeline.enabled = not self.isl_pipeline.enabled
        elif action == "confirm_speak":
            spoken = self.isl_pipeline.confirm_and_speak()
            if spoken:
                self.add_notification("info", "ISL Sentence Confirmed", spoken)
        elif action == "stop_speech":
            self.isl_pipeline.stop_speech()
        elif action == "toggle_auto_speak":
            self.isl_pipeline.auto_speak_on_confirm = not self.isl_pipeline.auto_speak_on_confirm
        else:
            raise ValueError(f"Unsupported ISL action '{action}'.")
        return self.get_isl_state()

    def load_sanket_model(self) -> Dict[str, Any]:
        """Verify SHA-256, load Sanket SignTransformer, and register in ModelRegistry."""
        bundle = self.sanket_loader.load(verify_checksum=True)
        self.model_registry.register_pretrained_model(
            model_id="pretrained_isl_sanket_v0_4_0",
            model_name="sanket_isl_transformer",
            version=4,
            gesture_type="isl_isolated",
            hand_mode="holistic_75",
            classes=bundle.labels,
            dataset_ref="INCLUDE (CC-BY-4.0)",
            algorithm="SignTransformer",
            model_path=bundle.checkpoint_path,
            sha256=str(bundle.metadata.get("expected_sha256", "")),
            compatibility="sanket-v0.4.0",
            metadata={
                "license": bundle.metadata.get("license"),
                "source_url": bundle.metadata.get("source_url"),
                "input_spec": {"landmarks": [1, "T", 75, 3], "mask": [1, "T", 75]},
            },
        )
        self.add_notification(
            "success",
            "Sanket ISL Model Loaded",
            f"Loaded {len(bundle.labels)} isolated ISL classes on {bundle.device}.",
        )
        return self.sanket_loader.get_status()

    def unload_sanket_model(self) -> Dict[str, Any]:
        self.sanket_loader.unload()
        self.sanket_engine.adapter.reset()
        self.add_notification("info", "Sanket ISL Model Unloaded", "Pretrained ISL model unloaded.")
        return self.sanket_loader.get_status()

    def load_isl_vision_model(self) -> Dict[str, Any]:
        """Load the single-hand/dual-hand ISL-Vision A-Z checkpoint."""
        self.isl_vision_model.load()
        self.add_notification(
            "success", "ISL-Vision Loaded", "Loaded the verified A-Z alphabet checkpoint."
        )
        return self.isl_vision_model.get_status()

    def unload_isl_vision_model(self) -> Dict[str, Any]:
        self.isl_vision_model.unload()
        self.isl_vision_last_prediction = None
        self.add_notification("info", "ISL-Vision Unloaded", "Alphabet checkpoint unloaded.")
        return self.isl_vision_model.get_status()

    # --- Module 7: Gesture OS Control Center ---

    def get_gesture_os_state(self) -> Dict[str, Any]:
        mappings = self.gesture_os.dispatcher.list_mappings()
        raw_state = self.gesture_os.dispatcher.state.value
        if self.os_last_error:
            status_label = "ERROR"
        elif raw_state == "emergency_stopped":
            status_label = "EMERGENCY_STOP"
        elif raw_state == "active":
            status_label = "ACTIVE"
        elif self.camera_status == "RUNNING":
            status_label = "READY"
        else:
            status_label = "DISABLED"

        is_win = sys.platform == "win32"
        return {
            "state": raw_state,
            "status_label": status_label,
            "last_error": self.os_last_error,
            "cursor_control_enabled": self.gesture_os.cursor_control_enabled,
            "registered_actions": sorted(self.gesture_os.dispatcher.registry.list_actions()),
            "capabilities": {
                "virtual_mouse": is_win,
                "click_and_drag": is_win,
                "scrolling": is_win,
                "volume": is_win,
                "brightness": is_win,
                "media": is_win,
                "keyboard": is_win,
                "window_control": is_win,
            },
            "mappings": [
                {
                    "mapping_id": m.mapping_id,
                    "gesture": m.gesture_name,
                    "action": m.action_name,
                    "hand": m.target,
                    "trigger_on": m.trigger_on,
                    "cooldown_sec": m.cooldown_sec,
                    "enabled": m.enabled,
                }
                for m in mappings
            ],
            "last_report": self.last_os_report,
            "mouse_sensitivity": round(float(self.gesture_os.mouse.config.sensitivity), 2),
            "scroll_speed": round(float(self.gesture_os.scroll.config.scroll_speed), 2),
            "pinch_threshold": round(float(self.gesture_os.click.config.pinch_threshold), 3),
        }

    # --- Module 8: Analytics & Performance ---

    def get_analytics(self) -> Dict[str, Any]:
        stats = self.dataset_labeler.get_statistics()
        models = self.model_registry.list_models()
        error_count = sum(1 for n in self.notifications if n.level == "error")
        return {
            "total_recognitions": self.total_recognitions,
            "gesture_counts": dict(self.gesture_counts),
            "error_count": error_count,
            "performance_history": list(self.performance_history),
            "dataset": {
                "total_samples": stats.total_samples,
                "counts_by_label": stats.counts_by_label,
                "counts_by_handedness": stats.counts_by_handedness,
                "counts_by_type": stats.counts_by_type,
                "session_count": stats.session_count,
            },
            "models": [
                {
                    "model_id": m.model_id,
                    "model_name": m.model_name,
                    "version": m.version,
                    "algorithm": m.algorithm,
                    "eval_accuracy": m.evaluation_metrics.get("eval_accuracy"),
                    "train_accuracy": m.evaluation_metrics.get("train_accuracy"),
                    "is_active": m.is_active,
                }
                for m in models
            ],
        }

    # --- Module 9: User Profiles ---

    def _load_profiles(self) -> None:
        default_profile = {
            "profile_id": "prof_default",
            "name": "Default Operator",
            "preferred_hand": "right",
            "cursor_sensitivity": 1.2,
            "recognition_threshold": round(float(self.config.smoothing.static_min_confidence), 2),
            "theme": "dark",
            "camera_index": self.config.camera.device_index,
        }
        if self._profiles_path.exists():
            try:
                data = json.loads(self._profiles_path.read_text(encoding="utf-8"))
                self._profiles = data.get("profiles") or [default_profile]
                self._active_profile_id = data.get("active_profile_id") or self._profiles[0]["profile_id"]
                return
            except Exception:
                pass
        self._profiles = [default_profile]
        self._active_profile_id = "prof_default"
        self._save_profiles()

    def _save_profiles(self) -> None:
        self._profiles_path.parent.mkdir(parents=True, exist_ok=True)
        self._profiles_path.write_text(
            json.dumps(
                {"active_profile_id": self._active_profile_id, "profiles": self._profiles},
                indent=2,
            ),
            encoding="utf-8",
        )

    def list_profiles(self) -> Dict[str, Any]:
        return {
            "active_profile_id": self._active_profile_id,
            "items": list(self._profiles),
        }

    def create_profile(
        self,
        *,
        name: str,
        preferred_hand: str = "right",
        cursor_sensitivity: float = 1.2,
        recognition_threshold: float = 0.7,
        theme: str = "dark",
        camera_index: int = 0,
    ) -> Dict[str, Any]:
        clean = name.strip()
        if not clean:
            raise ValueError("Profile name cannot be empty.")
        prof = {
            "profile_id": f"prof_{uuid.uuid4().hex[:8]}",
            "name": clean,
            "preferred_hand": preferred_hand,
            "cursor_sensitivity": float(cursor_sensitivity),
            "recognition_threshold": float(recognition_threshold),
            "theme": theme,
            "camera_index": int(camera_index),
        }
        self._profiles.append(prof)
        self._save_profiles()
        self.add_notification("success", "Profile Created", f"Created profile '{clean}'.")
        return prof

    def activate_profile(self, profile_id: str) -> Dict[str, Any]:
        prof = next((p for p in self._profiles if p["profile_id"] == profile_id), None)
        if prof is None:
            raise ValueError(f"Profile '{profile_id}' not found.")
        self._active_profile_id = profile_id
        self.gesture_os.mouse.config = replace(
            self.gesture_os.mouse.config, sensitivity=float(prof["cursor_sensitivity"])
        )
        self._save_profiles()
        self.add_notification("info", "Profile Activated", f"Switched to '{prof['name']}'.")
        return prof

    def delete_profile(self, profile_id: str) -> bool:
        if profile_id == "prof_default":
            raise ValueError("Cannot delete the default profile.")
        before = len(self._profiles)
        self._profiles = [p for p in self._profiles if p["profile_id"] != profile_id]
        if len(self._profiles) == before:
            return False
        if self._active_profile_id == profile_id:
            self._active_profile_id = "prof_default"
        self._save_profiles()
        return True

    # --- Module 10: Settings & Configuration ---

    def get_settings(self) -> Dict[str, Any]:
        return {
            "general": {
                "app_name": self.config.app_name,
                "version": self.config.version,
            },
            "camera": {
                "device_index": self.config.camera.device_index,
                "width": self.config.camera.width,
                "height": self.config.camera.height,
                "fps": self.config.camera.fps,
            },
            "recognition": {
                "static_confidence_threshold": self.config.smoothing.static_min_confidence,
                "smoothing_window": self.config.smoothing.static_window_size,
            },
            "isl": {
                "min_confidence": self.config.isl.min_confidence,
                "auto_speak_on_confirm": self.isl_pipeline.auto_speak_on_confirm,
            },
            "gesture_os": {
                "default_cooldown_sec": self.config.gesture_os.default_cooldown_sec,
                "cursor_control_enabled": self.gesture_os.cursor_control_enabled,
            },
            "storage": {
                "datasets_dir": self.config.studio.datasets_dir,
                "models_dir": self.config.studio.models_dir,
                "db_path": self.config.studio.db_path,
                "local_processing_only": True,
            },
        }

    def update_settings(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        cam = payload.get("camera", {})
        if cam:
            self.config = replace(
                self.config,
                camera=replace(
                    self.config.camera,
                    device_index=int(cam.get("device_index", self.config.camera.device_index)),
                    width=int(cam.get("width", self.config.camera.width)),
                    height=int(cam.get("height", self.config.camera.height)),
                    fps=int(cam.get("fps", self.config.camera.fps)),
                ),
            )
        rec = payload.get("recognition", {})
        if rec:
            self.config = replace(
                self.config,
                smoothing=replace(
                    self.config.smoothing,
                    static_min_confidence=float(
                        rec.get(
                            "static_confidence_threshold",
                            self.config.smoothing.static_min_confidence,
                        )
                    ),
                    static_window_size=int(
                        rec.get("smoothing_window", self.config.smoothing.static_window_size)
                    ),
                ),
            )
        isl = payload.get("isl", {})
        if "auto_speak_on_confirm" in isl:
            self.isl_pipeline.auto_speak_on_confirm = bool(isl["auto_speak_on_confirm"])
        self.add_notification("info", "Settings Saved", "Configuration updated.")
        return self.get_settings()

    def reset_settings(self) -> Dict[str, Any]:
        self.config = DEFAULT_CONFIG
        self.isl_pipeline.auto_speak_on_confirm = True
        self.add_notification("info", "Settings Reset", "Restored default configuration.")
        return self.get_settings()

    # --- Phase 7 Part A: Intelligence, Adaptive Learning, Benchmark & Automation ---

    def get_intelligence_state(self) -> Dict[str, Any]:
        adapt = self.adaptive_learning.get_profile_state(self._active_profile_id)
        return {
            "active_profile_id": self._active_profile_id,
            "adaptive_learning": {
                "opt_in_enabled": adapt.opt_in_enabled,
                "preferred_gestures": adapt.preferred_gestures,
                "threshold_offsets": adapt.threshold_offsets,
                "correction_count": adapt.correction_count,
                "history": adapt.history[-10:],
            },
            "two_hand_insight": dict(self.two_hand_insight),
            "recent_conflicts": list(self.last_conflicts),
            "automation": {
                "rules": self.automation.list_rules(),
                "history": self.automation.list_history()[:15],
            },
            "last_benchmark": self.last_benchmark,
        }

    def run_benchmark(self, iterations: int = 80) -> Dict[str, Any]:
        self.last_benchmark = benchmark_dict(iterations=iterations)
        self.add_notification(
            "info",
            "AI Benchmark Complete",
            f"Avg {self.last_benchmark['avg_latency_ms']} ms/frame (~{self.last_benchmark['estimated_throughput_fps']} FPS).",
        )
        return self.last_benchmark

    # --- Phase 8: System Health, Backup/Restore, Diagnostics & Updates ---

    def get_system_capabilities(self, probe_cameras: bool = False) -> Dict[str, Any]:
        return probe_system_capabilities(probe_cameras=probe_cameras)

    def get_db_health(self) -> Dict[str, Any]:
        return {
            "studio": ensure_db_health(self.config.studio.db_path),
            "isl": ensure_db_health(self.config.isl.db_path),
        }

    def create_workspace_backup(self) -> Dict[str, Any]:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        data_root = Path(self.config.studio.db_path).resolve().parents[1]
        out_zip = self._runtime_paths.backups_dir / f"gestureai_backup_{stamp}.zip"
        res = create_backup_archive(out_zip, data_root=data_root, app_version=self.config.version)
        self.add_notification("success", "Backup Created", f"Saved {res['file_count']} file(s) to {out_zip.name}.")
        return res

    def validate_workspace_backup(self, backup_path: str) -> Dict[str, Any]:
        return validate_backup_archive(backup_path)

    def restore_workspace_backup(self, backup_path: str, confirm_overwrite: bool) -> Dict[str, Any]:
        data_root = Path(self.config.studio.db_path).resolve().parents[1]
        res = restore_backup_archive(
            backup_path, target_data_root=data_root, confirm_overwrite=confirm_overwrite
        )
        self.add_notification("warning", "Backup Restored", f"Restored {res['restored_files']} file(s).")
        return res

    def export_diagnostics(self) -> Dict[str, Any]:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_zip = self._runtime_paths.backups_dir / f"gestureai_diagnostics_{stamp}.zip"
        res = export_diagnostic_bundle(out_zip, self, log_file=self._log_file)
        self.add_notification("info", "Diagnostics Exported", f"Sanitized report saved to {out_zip.name}.")
        return res

    def check_updates(self, manifest_data: Dict[str, Any]) -> Dict[str, Any]:
        checker = UpdateChecker(self.config.version)
        return checker.check_manifest(manifest_data)

    def get_feedback_badge_state(self) -> Dict[str, Any]:
        """Real live state for the Phase 2 Gesture Feedback Badge."""
        right_conf = float(self.right_hand.get("confidence", 0.0)) if self.right_hand.get("detected") else 0.0
        left_conf = float(self.left_hand.get("confidence", 0.0)) if self.left_hand.get("detected") else 0.0
        conf = max(right_conf, left_conf)
        os_state = self.gesture_os.dispatcher.state.value
        return {
            "gesture": self.current_gesture,
            "confidence": round(conf, 3),
            "active_mode": self.gesture_os.mode_manager.active_mode.value,
            "os_state": os_state,
            "paused": self.gesture_os.quick_pause.is_paused,
            "emergency_stopped": os_state == "emergency_stopped",
        }

    # --- Holo Desk Phase 3: Clap Wake-Up & Lifecycle ---

    def trigger_holo_wake(self) -> Dict[str, Any]:
        """Execute Holo Desk wake sequence: boot animation -> awake + TTS greeting."""
        if self.holo_state == "awake":
            return self.get_holodesk_state()
        self.holo_state = "booting"
        self.holo_boot_until = time.monotonic() + 1.4
        try:
            self.isl_pipeline.tts.speak("Holo Desk online. Voice commands ready.", is_confirmed=True)
        except Exception:
            pass
        self.add_notification("success", "Holo Desk Activated", "Double-clap wake sequence initiated.")
        return self.get_holodesk_state()

    def sleep_holo_desk(self) -> Dict[str, Any]:
        self.holo_state = "asleep"
        self.holo_boot_until = 0.0
        return self.get_holodesk_state()

    def get_holodesk_state_raw(self) -> str:
        if self.holo_state == "booting" and time.monotonic() >= self.holo_boot_until:
            self.holo_state = "awake"
        return self.holo_state

    def get_holodesk_state(self) -> Dict[str, Any]:
        self.get_holodesk_state_raw()
        return {
            "holo_state": self.holo_state,
            "mic": self.clap_detector.get_state(),
            "voice": self.voice_assistant.get_state(),
            "pending_actions": self.voice_assistant.drain_ui_actions(),
        }

    def get_holodesk_system_monitor(self) -> Dict[str, Any]:
        metrics = self.system_monitor.sample()
        hands_snap = self.get_latest_hands_snapshot()
        return {
            **metrics,
            "camera_status": self.camera_status,
            "tracking_status": hands_snap.get("tracking_status", "STOPPED"),
            "voice_status": self.voice_assistant.mic_status,
            "holo_state": self.get_holodesk_state_raw(),
        }

    def shutdown_services(self) -> None:
        self.clap_detector.disable()
        self.voice_assistant.disable()
        self.system_monitor.shutdown()
        self.live_runner.stop()
