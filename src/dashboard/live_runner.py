"""Background live camera and gesture recognition runner for the Command Center."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import cv2

from src.camera import Camera, CameraDisconnectedError, CameraInitializationError
from src.custom_gestures import (
    ActionManager,
    CustomGestureDefinition,
    CustomGestureRecognizer,
    GestureRecorder,
    RecordingConfig,
    RecordingStatus,
)
from src.gesture_os.os_core import OSExecutionState
from src.intelligence import (
    GestureIntelligenceEngine,
    OptimizedPredictionEngine,
    TwoHandIntelligenceEngine,
)
from src.recognition import PredictionSmoother, UnifiedGestureClassifier
from src.tracking import LandmarkTracker
from src.utils import FPSCounter
from src.vision import HandDetector, HandVisualizer

if TYPE_CHECKING:
    from src.dashboard.app_state import CommandCenterService

logger = logging.getLogger(__name__)


def _hand_payload(summary: Any, hand_label: str) -> Dict[str, Any]:
    if summary is None:
        return {
            "detected": False,
            "hand": hand_label,
            "gesture": "none",
            "gesture_type": "none",
            "static_gesture": "none",
            "dynamic_gesture": "none",
            "confidence": 0.0,
            "finger_count": 0,
            "palm_facing": "unknown",
        }
    return {
        "detected": True,
        "hand": hand_label,
        "gesture": summary.gesture,
        "gesture_type": summary.gesture_type,
        "static_gesture": summary.static_gesture,
        "dynamic_gesture": summary.dynamic_gesture,
        "confidence": round(float(summary.confidence), 3),
        "finger_count": int(summary.finger_count),
        "palm_facing": summary.palm_facing,
    }


class LiveVisionRunner:
    """Runs the Phases 1-5 vision & recognition pipeline in a background thread."""

    def __init__(self, service: "CommandCenterService") -> None:
        self._service = service
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._camera_index: int = service.config.camera.device_index
        self._recorder_lock = threading.Lock()
        self._active_recorder: Optional[GestureRecorder] = None
        self._last_recording_result: Optional[Dict[str, Any]] = None

    @property
    def is_running(self) -> bool:
        return bool(self._thread is not None and self._thread.is_alive())

    @property
    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    @property
    def camera_index(self) -> int:
        return self._camera_index

    def probe_cameras(self, max_index: int = 3) -> List[int]:
        """Return available camera device indices up to max_index."""
        found: List[int] = []
        for idx in range(max_index + 1):
            cap = cv2.VideoCapture(idx)
            try:
                if cap.isOpened():
                    found.append(idx)
            finally:
                cap.release()
        return found

    def start(self, camera_index: Optional[int] = None) -> None:
        """Start background live recognition if not already running."""
        if self.is_running:
            return
        if camera_index is not None:
            self._camera_index = int(camera_index)
        self._stop_event.clear()
        self._pause_event.clear()
        self._service.camera_error = None
        self._service.camera_status = "STARTING"
        self._thread = threading.Thread(
            target=self._run_loop,
            name="GestureAI-LiveRunner",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop background live recognition and release camera resources."""
        self._stop_event.set()
        self._pause_event.clear()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        with self._frame_lock:
            self._latest_jpeg = None
        self._service.camera_status = "STOPPED"
        self._service.hands_detected = 0
        self._service.current_gesture = "none"
        self._service.fps = 0.0
        self._service.latency_ms = 0.0

    def set_paused(self, paused: bool) -> bool:
        """Pause or resume live preview & frame processing."""
        if paused:
            self._pause_event.set()
            if self.is_running:
                self._service.camera_status = "PAUSED"
        else:
            self._pause_event.clear()
            if self.is_running:
                self._service.camera_status = "RUNNING"
        return self.is_paused

    def get_latest_jpeg(self) -> Optional[bytes]:
        """Return the latest JPEG-encoded annotated preview frame."""
        with self._frame_lock:
            return self._latest_jpeg

    def start_recording(
        self, gesture: CustomGestureDefinition, duration_sec: float = 2.0
    ) -> Dict[str, Any]:
        """Attach a GestureRecorder to the active live camera loop."""
        if not self.is_running:
            raise RuntimeError("Start Live Recognition camera before recording samples.")
        with self._recorder_lock:
            if (
                self._active_recorder is not None
                and self._active_recorder.status == RecordingStatus.RECORDING
            ):
                raise RuntimeError("A recording is already in progress.")
            rec = GestureRecorder(
                gesture=gesture,
                config=RecordingConfig(sample_duration_sec=float(duration_sec)),
            )
            rec.start_recording(timestamp=time.perf_counter())
            self._active_recorder = rec
            self._last_recording_result = {
                "status": "recording",
                "gesture_id": gesture.gesture_id,
                "gesture_name": gesture.name,
                "duration_sec": float(duration_sec),
                "elapsed_sec": 0.0,
            }
            return dict(self._last_recording_result)

    def cancel_recording(self) -> Dict[str, Any]:
        """Cancel any active sample recording."""
        with self._recorder_lock:
            if self._active_recorder is not None:
                self._active_recorder.cancel_recording()
                self._active_recorder = None
            self._last_recording_result = {"status": "cancelled"}
            return dict(self._last_recording_result)

    def get_recording_status(self) -> Dict[str, Any]:
        """Return current or most recent recording status."""
        with self._recorder_lock:
            if self._active_recorder is not None:
                return {
                    "status": self._active_recorder.status.value,
                    "gesture_id": self._active_recorder.gesture.gesture_id,
                    "gesture_name": self._active_recorder.gesture.name,
                    "duration_sec": self._active_recorder.config.sample_duration_sec,
                    "elapsed_sec": round(self._active_recorder.elapsed_duration(), 2),
                }
            return dict(self._last_recording_result or {"status": "idle"})

    def _run_loop(self) -> None:
        cfg = self._service.config
        cam_cfg = replace(cfg.camera, device_index=self._camera_index)
        tracker = LandmarkTracker()
        classifier = UnifiedGestureClassifier(cfg)
        smoother = PredictionSmoother(cfg.smoothing)
        visualizer = HandVisualizer(cfg.visualization)
        fps_counter = FPSCounter()
        custom_recognizer = CustomGestureRecognizer(self._service.model_registry)
        custom_recognizer.refresh_active_models()
        intelligence = GestureIntelligenceEngine()
        optimizer = OptimizedPredictionEngine()
        two_hand_intel = TwoHandIntelligenceEngine()
        action_manager = ActionManager(db_path=cfg.studio.db_path)

        try:
            with (
                Camera(cam_cfg) as camera,
                HandDetector(cfg.hand_detection) as detector,
            ):
                self._service.camera_status = "PAUSED" if self.is_paused else "RUNNING"
                self._service.add_notification(
                    "success",
                    "Live Recognition Started",
                    f"Camera {self._camera_index} active ({cam_cfg.width}x{cam_cfg.height}).",
                )

                while not self._stop_event.is_set():
                    if self._pause_event.is_set():
                        time.sleep(0.05)
                        continue

                    t0 = time.perf_counter()
                    frame = camera.read_frame()
                    frame_h, frame_w = frame.shape[:2]
                    detected_hands = detector.detect(frame)
                    tracked_frame = tracker.extract(detected_hands, frame_w, frame_h)
                    ts = time.perf_counter()
                    fps = fps_counter.tick()

                    # Feed active Studio GestureRecorder if a recording is running
                    with self._recorder_lock:
                        rec = self._active_recorder
                        if rec is not None and rec.status == RecordingStatus.RECORDING:
                            completed = rec.process_frame(tracked_frame, timestamp=ts)
                            if completed is not None:
                                if completed.is_valid:
                                    try:
                                        saved = self._service.dataset_collector.add_sample(completed)
                                        self._last_recording_result = {
                                            "status": "completed",
                                            "sample_id": saved.sample_id,
                                            "gesture_id": saved.gesture_id,
                                            "gesture_name": saved.gesture_label,
                                            "frame_count": saved.frame_count,
                                        }
                                        self._service.add_notification(
                                            "success",
                                            "Sample Recorded",
                                            f"Saved {saved.frame_count} frames for '{saved.gesture_label}'.",
                                        )
                                    except Exception as exc:
                                        self._last_recording_result = {
                                            "status": "failed",
                                            "reason": str(exc),
                                        }
                                        self._service.add_notification(
                                            "warning", "Sample Save Failed", str(exc)
                                        )
                                else:
                                    self._last_recording_result = {
                                        "status": "rejected",
                                        "reason": completed.rejection_reason or "Invalid sample",
                                    }
                                    self._service.add_notification(
                                        "warning",
                                        "Sample Rejected",
                                        completed.rejection_reason or "Missing required hand(s).",
                                    )
                                self._active_recorder = None

                    if self._service.active_mode == "isl":
                        payload = self._service.isl_pipeline.process_frame(
                            tracked_frame, timestamp=ts
                        )
                        if self._service.sanket_loader.is_loaded:
                            sanket_pred = self._service.sanket_engine.process_bgr_frame(frame)
                            if sanket_pred.recognition_status == "PREDICTED":
                                self._service.record_isl_prediction(
                                    label=sanket_pred.sign_label,
                                    confidence=sanket_pred.confidence,
                                    hands_detected=len(tracked_frame.hands),
                                    detected_hand=sanket_pred.hand_status,
                                    category="sanket_isl_262",
                                )
                        if self._service.isl_vision_model.is_loaded:
                            alphabet_pred = self._service.isl_vision_model.predict(tracked_frame)
                            self._service.isl_vision_last_prediction = alphabet_pred
                            self._service.isl_live_sign = alphabet_pred.letter.lower()
                            self._service.isl_live_confidence = alphabet_pred.confidence
                            self._service.isl_practice.evaluate_prediction(alphabet_pred, now=ts)
                            if alphabet_pred.status == "PREDICTED":
                                self._service.live_captions.ingest_prediction(
                                    label=alphabet_pred.letter,
                                    confidence=alphabet_pred.confidence,
                                    timestamp=ts,
                                    category="isl_vision_alphabet",
                                )
                                self._service.record_isl_prediction(
                                    label=alphabet_pred.letter,
                                    confidence=alphabet_pred.confidence,
                                    hands_detected=alphabet_pred.hand_count,
                                    detected_hand=(
                                        "Both" if alphabet_pred.hand_count == 2
                                        else tracked_frame.hands[0].handedness
                                    ),
                                    category="isl_vision_alphabet",
                                )
                        annotated = self._service.isl_pipeline.render_frame(
                            frame, tracked_frame, payload, fps=fps
                        )
                        latency_ms = (time.perf_counter() - t0) * 1000.0
                        self._service.record_isl_prediction(
                            label=payload.current_sign,
                            confidence=payload.confidence,
                            hands_detected=len(tracked_frame.hands),
                            detected_hand=(
                                "Both"
                                if len(tracked_frame.hands) >= 2
                                else (tracked_frame.hands[0].handedness if tracked_frame.hands else "none")
                            ),
                            category=payload.category,
                        )
                        self._service.publish_hands_frame(
                            tracked_frame,
                            timestamp=ts,
                            tracking_status="TRACKING" if tracked_frame.hands else "NO_HANDS",
                            frame_width=frame.shape[1],
                            frame_height=frame.shape[0],
                            left_gesture=left_payload["gesture"],
                            right_gesture=right_payload["gesture"],
                            primary_gesture=primary_gesture,
                        )
                        self._service.record_telemetry(
                            fps=fps,
                            latency_ms=latency_ms,
                            hands_detected=len(tracked_frame.hands),
                            current_gesture=payload.current_sign,
                        )
                    else:
                        raw_output = classifier.classify(tracked_frame, timestamp=ts)
                        custom_frame = custom_recognizer.predict(tracked_frame)
                        merged_output = custom_recognizer.merge_with_phase2(
                            raw_output, custom_frame
                        )
                        intelligent = intelligence.enhance(
                            merged_output, active_mode=self._service.active_mode
                        )
                        optimized_output = optimizer.optimize(intelligent.output)
                        stabilized = smoother.smooth(optimized_output)
                        action_manager.process_output(stabilized)
                        if (
                            self._service.active_mode != "holo_desk"
                            and self._service.gesture_os.dispatcher.state
                            in (OSExecutionState.ACTIVE, OSExecutionState.PAUSED)
                        ):
                            os_report = self._service.gesture_os.process_frame(stabilized, tracked_frame)
                            self._service.last_os_report = {
                                "cursor_pos": list(os_report.cursor_pos) if os_report.cursor_pos else None,
                                "drag_state": os_report.drag_state,
                                "actions_executed": [
                                    {"action": a.action_name, "success": a.success, "message": a.message}
                                    for a in os_report.actions_executed
                                ],
                                "latency_ms": os_report.latency_ms,
                            }
                        self._service.auto_lock.process_frame(frame, now=ts)

                        left_g = stabilized.left_gesture or "none"
                        right_g = stabilized.right_gesture or "none"
                        th_res = two_hand_intel.analyze(tracked_frame, left_g, right_g)
                        self._service.two_hand_insight = {
                            "both_present": th_res.both_present,
                            "inter_hand_distance": th_res.inter_hand_distance,
                            "relative_layout": th_res.relative_layout,
                            "motion_relation": th_res.motion_relation,
                            "contextual_shortcut": th_res.contextual_shortcut,
                        }
                        if intelligent.conflicts:
                            self._service.last_conflicts = [
                                {
                                    "target": c.target,
                                    "candidates": list(c.candidates),
                                    "winner": c.winner,
                                    "reason": c.reason,
                                }
                                for c in intelligent.conflicts
                            ]
                        primary_for_auto = (
                            th_res.contextual_shortcut
                            or (right_g if right_g not in ("none", "unknown") else left_g)
                        )
                        self._service.automation.process_gesture(
                            primary_for_auto,
                            timestamp=ts,
                            active_mode=self._service.active_mode,
                        )

                        annotated = visualizer.render(
                            frame,
                            tracked_frame,
                            fps=fps,
                            camera_status="CONNECTED",
                            gesture_output=stabilized,
                            os_status=self._service.gesture_os.dispatcher.state.value,
                        )

                        latency_ms = (time.perf_counter() - t0) * 1000.0
                        left_payload = _hand_payload(stabilized.raw.left_hand, "Left")
                        if stabilized.left_gesture is not None:
                            left_payload["gesture"] = stabilized.left_gesture
                            left_payload["confidence"] = round(float(stabilized.left_confidence), 3)
                        right_payload = _hand_payload(stabilized.raw.right_hand, "Right")
                        if stabilized.right_gesture is not None:
                            right_payload["gesture"] = stabilized.right_gesture
                            right_payload["confidence"] = round(float(stabilized.right_confidence), 3)

                        combined_raw = stabilized.raw.combined_gesture
                        combined_name = stabilized.combined_gesture or "none"
                        combined_detected = bool(
                            combined_raw.detected or combined_name not in ("none", "unknown")
                        )
                        primary_gesture = (
                            combined_name
                            if combined_name not in ("none", "unknown")
                            else (
                                left_payload["gesture"]
                                if left_payload["gesture"] not in ("none", "unknown")
                                else right_payload["gesture"]
                            )
                        )
                        self._service.publish_hands_frame(
                            tracked_frame,
                            timestamp=ts,
                            tracking_status="TRACKING" if tracked_frame.hands else "NO_HANDS",
                            frame_width=frame.shape[1],
                            frame_height=frame.shape[0],
                            left_gesture=left_payload["gesture"],
                            right_gesture=right_payload["gesture"],
                            primary_gesture=primary_gesture,
                        )
                        self._service.record_telemetry(
                            fps=fps,
                            latency_ms=latency_ms,
                            hands_detected=stabilized.raw.hands_detected,
                            current_gesture=primary_gesture,
                            left_hand=left_payload,
                            right_hand=right_payload,
                            combined_gesture={
                                "name": combined_name,
                                "detected": combined_detected,
                                "confidence": round(float(stabilized.combined_confidence), 3),
                            },
                        )

                    ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ok:
                        with self._frame_lock:
                            self._latest_jpeg = buf.tobytes()

        except (CameraInitializationError, CameraDisconnectedError) as exc:
            logger.error("Live camera failure: %s", exc)
            self._service.camera_status = "ERROR"
            self._service.camera_error = str(exc)
            self._service.add_notification("error", "Camera Error", str(exc))
        except Exception as exc:
            logger.exception("Unexpected error in LiveVisionRunner: %s", exc)
            self._service.camera_status = "ERROR"
            self._service.camera_error = str(exc)
            self._service.add_notification("error", "Live Pipeline Error", str(exc))
        finally:
            if self._service.camera_status != "ERROR":
                self._service.camera_status = "STOPPED"
