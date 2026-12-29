"""FastAPI server exposing GestureAI Phases 1-5 to the Command Center UI."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.custom_gestures import (
    DuplicateGestureError,
    GestureCategory,
    GestureManagementError,
    GestureNotFoundError,
    HandednessRequirement,
    ModelRegistryError,
    TrainingError,
)
from src.dashboard.app_state import CommandCenterService
from src.isl.isl_vision_model import ISLVisionLoadError
from src.gesture_os.gesture_wheel import (
    GestureWheelConfig,
    WheelSectorItem,
    validate_wheel_config,
)
from src.gesture_os.mode_manager import InteractionMode
from src.gesture_os.os_core import GestureOSError
from src.isl import SanketModelLoadError
from src.platform.cameras import CameraFeedConfig, load_cameras_config, save_cameras_config
from src.platform import BackupError, LaunchAuthManager, SecurityConfig, get_runtime_paths


class ModeRequest(BaseModel):
    """Request body for switching active Command Center mode."""

    mode: str


class LiveStartRequest(BaseModel):
    """Request body for starting live webcam recognition."""

    camera_index: int = 0
    mode: Optional[str] = None


class LivePauseRequest(BaseModel):
    """Request body for pausing or resuming live preview."""

    paused: bool


class CreateGestureRequest(BaseModel):
    """Request body for creating a custom gesture."""

    name: str
    category: str
    description: str = ""
    handedness: Optional[str] = None


class UpdateGestureRequest(BaseModel):
    """Request body for updating a custom gesture."""

    name: Optional[str] = None
    description: Optional[str] = None
    handedness: Optional[str] = None


class RecordStartRequest(BaseModel):
    """Request body for starting a live sample recording."""

    gesture_id: str
    duration_sec: float = 2.0


class TrainModelRequest(BaseModel):
    """Request body for training a custom gesture model."""

    model_name: str
    algorithm: str = "random_forest"
    gesture_type: str = "static"
    hand_mode: str = "single_hand"
    n_estimators: int = 120
    svm_c: float = 2.0
    knn_neighbors: int = 3
    random_seed: int = 42
    activate: bool = True


class ISLActionRequest(BaseModel):
    """Request body for ISL text/sentence/speech actions."""

    action: str


class GestureOSConfigRequest(BaseModel):
    """Request body for updating Gesture OS sensitivity/thresholds."""

    cursor_control_enabled: Optional[bool] = None
    mouse_sensitivity: Optional[float] = None
    scroll_speed: Optional[float] = None
    pinch_threshold: Optional[float] = None


class CreateProfileRequest(BaseModel):
    """Request body for creating a user profile."""

    name: str
    preferred_hand: str = "right"
    cursor_sensitivity: float = 1.2
    recognition_threshold: float = 0.7
    theme: str = "dark"
    camera_index: int = 0


class AdaptiveOptInRequest(BaseModel):
    """Request body for toggling adaptive learning opt-in."""

    enabled: bool


class AdaptiveFeedbackRequest(BaseModel):
    """Request body for submitting an explicit user correction."""

    predicted_gesture: str
    corrected_gesture: str
    consent_confirmed: bool = False


class AutomationRuleRequest(BaseModel):
    """Request body for creating a safe multi-step gesture automation rule."""

    name: str
    sequence: List[str]
    action_type: str
    action_param: str = ""
    required_mode: Optional[str] = None
    requires_confirmation: bool = False


class RestoreBackupRequest(BaseModel):
    """Request body for restoring a validated backup archive."""

    backup_path: str
    confirm_overwrite: bool = False


def create_app(
    service: Optional[CommandCenterService] = None,
    auth_manager: Optional[LaunchAuthManager] = None,
) -> FastAPI:
    """Create and configure the FastAPI Command Center application."""
    svc = service or CommandCenterService()
    auth = auth_manager or LaunchAuthManager(SecurityConfig())

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        yield
        svc.shutdown_services()
        auth.invalidate()

    app = FastAPI(
        title="GestureAI Command Center API",
        version=svc.config.version,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=sorted(auth.config.trusted_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "X-GestureAI-Token"],
    )

    @app.middleware("http")
    async def security_and_auth_middleware(request: Request, call_next: Any) -> Any:
        raw_host = request.headers.get("host")
        if not auth.is_valid_host(raw_host):
            return JSONResponse(status_code=403, content={"detail": "Invalid Host header."})

        raw_origin = request.headers.get("origin")
        if not auth.is_valid_origin(raw_origin, raw_host):
            return JSONResponse(status_code=403, content={"detail": "Untrusted Origin."})

        if request.url.path.startswith("/api/"):
            token = auth.extract_token_from_headers_and_query(
                request.headers.get("authorization"),
                request.headers.get("x-gestureai-token"),
                request.query_params.get("token"),
            )
            if not auth.verify_token(token):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Missing or invalid per-launch authentication token."},
                )

        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "error_type": type(exc).__name__},
        )

    app.state.service = svc
    app.state.auth = auth

    @app.get("/api/health")
    def health() -> Dict[str, str]:
        return {"status": "ok", "version": svc.config.version}

    @app.get("/api/status")
    def status() -> Dict[str, Any]:
        return svc.get_status()

    @app.get("/api/notifications")
    def get_notifications() -> Dict[str, Any]:
        return {"items": svc.list_notifications()}

    @app.delete("/api/notifications")
    def clear_notifications() -> Dict[str, str]:
        svc.clear_notifications()
        return {"status": "cleared"}

    @app.post("/api/emergency-stop")
    def emergency_stop() -> Dict[str, Any]:
        return svc.trigger_emergency_stop("Triggered from Command Center header")

    @app.post("/api/mode")
    def set_mode(payload: ModeRequest) -> Dict[str, str]:
        try:
            return svc.set_active_mode(payload.mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/live/cameras")
    def list_cameras() -> Dict[str, List[int]]:
        return {"cameras": svc.live_runner.probe_cameras()}

    @app.post("/api/live/start")
    def start_live(payload: Optional[LiveStartRequest] = None) -> Dict[str, Any]:
        req = payload or LiveStartRequest()
        if req.mode is not None:
            try:
                svc.set_active_mode(req.mode)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        svc.live_runner.start(camera_index=req.camera_index)
        return {
            "camera_status": svc.camera_status,
            "camera_index": svc.live_runner.camera_index,
            "active_mode": svc.active_mode,
        }

    @app.post("/api/live/stop")
    def stop_live() -> Dict[str, str]:
        svc.live_runner.stop()
        return {"camera_status": svc.camera_status}

    @app.post("/api/live/pause")
    def pause_live(payload: LivePauseRequest) -> Dict[str, Any]:
        paused = svc.live_runner.set_paused(payload.paused)
        return {"paused": paused, "camera_status": svc.camera_status}

    @app.get("/api/live/stream")
    async def live_stream() -> StreamingResponse:
        if not svc.live_runner.is_running:
            raise HTTPException(status_code=409, detail="Live recognition is not running.")

        async def frame_generator() -> AsyncGenerator[bytes, None]:
            while svc.live_runner.is_running:
                frame_bytes = svc.live_runner.get_latest_jpeg()
                if frame_bytes is not None:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                    )
                await asyncio.sleep(0.03)

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get("/api/studio/gestures")
    def list_studio_gestures(
        category: Optional[str] = None, search: Optional[str] = None
    ) -> Dict[str, Any]:
        cat_enum: Optional[GestureCategory] = None
        if category:
            try:
                cat_enum = GestureCategory(category)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid category '{category}'.") from exc
        gestures = svc.gesture_manager.list_gestures(category=cat_enum)
        all_samples = svc.dataset_collector.list_samples()
        counts: Dict[str, int] = {}
        for sample in all_samples:
            counts[sample.gesture_id] = counts.get(sample.gesture_id, 0) + 1

        q = (search or "").strip().lower()
        items = []
        for g in gestures:
            if q and q not in g.name.lower() and q not in g.description.lower():
                continue
            item = g.to_dict()
            item["sample_count"] = counts.get(g.gesture_id, 0)
            items.append(item)
        return {"items": items}

    @app.post("/api/studio/gestures", status_code=201)
    def create_studio_gesture(payload: CreateGestureRequest) -> Dict[str, Any]:
        try:
            cat = GestureCategory(payload.category)
            hand = HandednessRequirement(payload.handedness) if payload.handedness else None
            created = svc.gesture_manager.create_gesture(
                name=payload.name,
                category=cat,
                description=payload.description,
                handedness=hand,
            )
            svc.add_notification("success", "Gesture Created", f"Created custom gesture '{created.name}'.")
            data = created.to_dict()
            data["sample_count"] = 0
            return data
        except DuplicateGestureError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ValueError, GestureManagementError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/studio/gestures/{gesture_id}")
    def update_studio_gesture(gesture_id: str, payload: UpdateGestureRequest) -> Dict[str, Any]:
        try:
            hand = HandednessRequirement(payload.handedness) if payload.handedness else None
            updated = svc.gesture_manager.update_gesture(
                gesture_id,
                name=payload.name,
                description=payload.description,
                handedness=hand,
            )
            svc.add_notification("info", "Gesture Updated", f"Updated '{updated.name}' (v{updated.version}).")
            data = updated.to_dict()
            data["sample_count"] = len(svc.dataset_collector.list_samples(gesture_id))
            return data
        except GestureNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except DuplicateGestureError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ValueError, GestureManagementError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/studio/gestures/{gesture_id}")
    def delete_studio_gesture(gesture_id: str) -> Dict[str, str]:
        try:
            gesture = svc.gesture_manager.get_gesture(gesture_id)
            svc.gesture_manager.delete_gesture(gesture_id)
            svc.add_notification("info", "Gesture Deleted", f"Deleted custom gesture '{gesture.name}'.")
            return {"status": "deleted", "gesture_id": gesture_id}
        except GestureNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/studio/samples")
    def list_studio_samples(gesture_id: Optional[str] = None) -> Dict[str, Any]:
        samples = svc.dataset_collector.list_samples(gesture_id=gesture_id)
        stats = svc.dataset_labeler.get_statistics()
        return {
            "items": [asdict(s) for s in samples],
            "stats": {
                "total_samples": stats.total_samples,
                "counts_by_label": stats.counts_by_label,
                "counts_by_handedness": stats.counts_by_handedness,
                "counts_by_type": stats.counts_by_type,
                "session_count": stats.session_count,
                "imbalance_warnings": list(stats.imbalance_warnings),
            },
        }

    @app.delete("/api/studio/samples/{sample_id}")
    def delete_studio_sample(sample_id: str) -> Dict[str, str]:
        deleted = svc.dataset_labeler.delete_sample(
            sample_id, reason="Deleted from Command Center Studio"
        )
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")
        svc.add_notification("info", "Sample Deleted", f"Removed sample '{sample_id}'.")
        return {"status": "deleted", "sample_id": sample_id}

    @app.get("/api/studio/record/status")
    def studio_record_status() -> Dict[str, Any]:
        return svc.live_runner.get_recording_status()

    @app.post("/api/studio/record/start")
    def studio_record_start(payload: RecordStartRequest) -> Dict[str, Any]:
        try:
            gesture = svc.gesture_manager.get_gesture(payload.gesture_id)
            return svc.live_runner.start_recording(gesture, duration_sec=payload.duration_sec)
        except GestureNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/studio/record/cancel")
    def studio_record_cancel() -> Dict[str, Any]:
        return svc.live_runner.cancel_recording()

    @app.get("/api/models")
    def list_models(model_name: Optional[str] = None) -> Dict[str, Any]:
        records = svc.model_registry.list_models(model_name=model_name)
        return {"items": [asdict(r) for r in records]}

    @app.get("/api/models/training-status")
    def get_training_status() -> Dict[str, Any]:
        return dict(svc.training_status)

    @app.post("/api/models/train", status_code=201)
    def train_model(payload: TrainModelRequest) -> Dict[str, Any]:
        try:
            return svc.train_custom_model(
                model_name=payload.model_name,
                algorithm=payload.algorithm,
                gesture_type=payload.gesture_type,
                hand_mode=payload.hand_mode,
                n_estimators=payload.n_estimators,
                svm_c=payload.svm_c,
                knn_neighbors=payload.knn_neighbors,
                random_seed=payload.random_seed,
                activate=payload.activate,
            )
        except (ValueError, TrainingError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/models/{model_id}/activate")
    def activate_model(model_id: str) -> Dict[str, Any]:
        try:
            rec = svc.model_registry.activate_model(model_id)
            svc.add_notification("info", "Model Activated", f"'{rec.model_name}' v{rec.version} activated.")
            return asdict(rec)
        except ModelRegistryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/models/{model_id}/deactivate")
    def deactivate_model(model_id: str) -> Dict[str, Any]:
        try:
            rec = svc.model_registry.deactivate_model(model_id)
            svc.add_notification("info", "Model Deactivated", f"'{rec.model_name}' v{rec.version} deactivated.")
            return asdict(rec)
        except ModelRegistryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/models/{model_id}")
    def delete_model(model_id: str) -> Dict[str, str]:
        deleted = svc.model_registry.delete_model(model_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")
        svc.add_notification("info", "Model Deleted", f"Removed model '{model_id}'.")
        return {"status": "deleted", "model_id": model_id}

    # --- Module 6: ISL Translation ---

    @app.get("/api/isl/state")
    def get_isl_state() -> Dict[str, Any]:
        return svc.get_isl_state()

    @app.post("/api/isl/action")
    def isl_action(payload: ISLActionRequest) -> Dict[str, Any]:
        try:
            return svc.perform_isl_action(payload.action)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/isl/sanket/status")
    def get_sanket_status() -> Dict[str, Any]:
        return svc.sanket_loader.get_status()

    @app.post("/api/isl/sanket/load")
    def load_sanket_model() -> Dict[str, Any]:
        try:
            return svc.load_sanket_model()
        except SanketModelLoadError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/isl/sanket/unload")
    def unload_sanket_model() -> Dict[str, Any]:
        return svc.unload_sanket_model()

    @app.get("/api/isl/vision/status")
    def get_isl_vision_status() -> Dict[str, Any]:
        return svc.isl_vision_model.get_status()

    @app.post("/api/isl/vision/load")
    def load_isl_vision_model() -> Dict[str, Any]:
        try:
            return svc.load_isl_vision_model()
        except ISLVisionLoadError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/isl/vision/unload")
    def unload_isl_vision_model() -> Dict[str, Any]:
        return svc.unload_isl_vision_model()

    # --- Module 7: Gesture OS Control Center ---

    @app.get("/api/gesture-os/state")
    def get_gesture_os_state() -> Dict[str, Any]:
        return svc.get_gesture_os_state()

    @app.post("/api/gesture-os/enable")
    def enable_gesture_os() -> Dict[str, Any]:
        try:
            svc.os_last_error = None
            svc.gesture_os.safety.master_enable()
            svc.add_notification("success", "Gesture OS Enabled", "Desktop interaction is active.")
            return svc.get_gesture_os_state()
        except GestureOSError as exc:
            svc.os_last_error = str(exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/gesture-os/disable")
    def disable_gesture_os() -> Dict[str, Any]:
        svc.os_last_error = None
        svc.gesture_os.safety.master_disable()
        svc.add_notification("info", "Gesture OS Disabled", "Desktop interaction paused.")
        return svc.get_gesture_os_state()

    @app.post("/api/gesture-os/reset-estop")
    def reset_gesture_os_estop() -> Dict[str, Any]:
        svc.os_last_error = None
        svc.gesture_os.dispatcher.reset_emergency_stop()
        svc.add_notification("info", "Emergency Stop Cleared", "Gesture OS returned to disabled state.")
        return svc.get_gesture_os_state()

    @app.post("/api/gesture-os/mappings/{mapping_id}/toggle")
    def toggle_gesture_os_mapping(mapping_id: str) -> Dict[str, Any]:
        if not svc.gesture_os.dispatcher.set_mapping_enabled(
            mapping_id,
            not next(
                (m.enabled for m in svc.gesture_os.dispatcher.list_mappings() if m.mapping_id == mapping_id),
                True,
            ),
        ):
            raise HTTPException(status_code=404, detail="Mapping not found.")
        return svc.get_gesture_os_state()

    @app.post("/api/gesture-os/config")
    def update_gesture_os_config(payload: GestureOSConfigRequest) -> Dict[str, Any]:
        if payload.cursor_control_enabled is not None:
            svc.gesture_os.cursor_control_enabled = payload.cursor_control_enabled
        if payload.mouse_sensitivity is not None:
            svc.gesture_os.mouse.config = replace(
                svc.gesture_os.mouse.config, sensitivity=float(payload.mouse_sensitivity)
            )
        if payload.scroll_speed is not None:
            svc.gesture_os.scroll.config = replace(
                svc.gesture_os.scroll.config, scroll_speed=float(payload.scroll_speed)
            )
        if payload.pinch_threshold is not None:
            svc.gesture_os.click.config = replace(
                svc.gesture_os.click.config, pinch_threshold=float(payload.pinch_threshold)
            )
        return svc.get_gesture_os_state()

    # --- Phases 1-3: Modes, Gesture Wheel, Quick Pause, Air Dial, App Context, Interactive Tools ---

    @app.get("/api/gesture-os/modes")
    def get_interaction_modes() -> Dict[str, Any]:
        return svc.gesture_os.mode_manager.get_state()

    @app.post("/api/gesture-os/modes/{mode}")
    def switch_interaction_mode(mode: str) -> Dict[str, Any]:
        try:
            target = InteractionMode(mode)
            svc.gesture_os.mode_manager.switch_mode(target, reason="dashboard_api")
            return svc.gesture_os.mode_manager.get_state()
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/gesture-os/quick-pause")
    def quick_pause_action(payload: Dict[str, Any]) -> Dict[str, Any]:
        action = str(payload.get("action", "")).lower()
        if action == "pause":
            ok = svc.gesture_os.quick_pause.pause("dashboard_api")
        elif action == "resume":
            ok = svc.gesture_os.quick_pause.resume("dashboard_api")
        else:
            raise HTTPException(status_code=400, detail="action must be 'pause' or 'resume'.")
        return {"ok": ok, **svc.gesture_os.quick_pause.get_state()}

    @app.get("/api/gesture-os/feedback-badge")
    def get_feedback_badge() -> Dict[str, Any]:
        return svc.get_feedback_badge_state()

    @app.get("/api/gesture-os/wheel")
    def get_gesture_wheel() -> Dict[str, Any]:
        return svc.gesture_os.wheel.get_state()

    @app.put("/api/gesture-os/wheel")
    def update_gesture_wheel(payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            cur = svc.gesture_os.wheel.config
            new_cfg = GestureWheelConfig(
                controlling_hand=str(payload.get("controlling_hand", cur.controlling_hand)),
                open_hold_sec=float(payload.get("open_hold_sec", cur.open_hold_sec)),
                idle_timeout_sec=float(payload.get("idle_timeout_sec", cur.idle_timeout_sec)),
                dead_zone=float(payload.get("dead_zone", cur.dead_zone)),
                sensitivity=float(payload.get("sensitivity", cur.sensitivity)),
                smoothing_alpha=float(payload.get("smoothing_alpha", cur.smoothing_alpha)),
                main_ring=[WheelSectorItem(**item) for item in payload.get("main_ring", [])]
                if "main_ring" in payload
                else list(cur.main_ring),
                outer_ring=[WheelSectorItem(**item) for item in payload.get("outer_ring", [])]
                if "outer_ring" in payload
                else list(cur.outer_ring),
            )
            validate_wheel_config(new_cfg)
            svc.gesture_os.wheel.config = new_cfg
            return svc.gesture_os.wheel.get_state()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/gesture-os/wheel/reset")
    def reset_gesture_wheel() -> Dict[str, Any]:
        svc.gesture_os.wheel.config = GestureWheelConfig.default()
        return svc.gesture_os.wheel.get_state()

    @app.post("/api/gesture-os/wheel/confirm-pending")
    def confirm_wheel_pending() -> Dict[str, Any]:
        ok, msg = svc.gesture_os.wheel.confirm_pending_action()
        return {"ok": ok, "message": msg, "wheel": svc.gesture_os.wheel.get_state()}

    @app.get("/api/gesture-os/app-context")
    def get_app_context() -> Dict[str, Any]:
        return svc.gesture_os.app_context.get_state()

    @app.get("/api/gesture-os/air-dial")
    def get_air_dial() -> Dict[str, Any]:
        return svc.gesture_os.air_dial.get_state()

    @app.post("/api/gesture-os/air-dial")
    def configure_air_dial(payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            if "target" in payload:
                svc.gesture_os.air_dial.set_target(str(payload["target"]))
            if "sensitivity" in payload:
                svc.gesture_os.air_dial.config.sensitivity = max(
                    0.2, min(3.0, float(payload["sensitivity"]))
                )
            return svc.gesture_os.air_dial.get_state()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/gesture-os/air-drawing")
    def get_air_drawing() -> Dict[str, Any]:
        return svc.gesture_os.air_drawing.get_state()

    @app.post("/api/gesture-os/air-drawing")
    def control_air_drawing(payload: Dict[str, Any]) -> Dict[str, Any]:
        action = str(payload.get("action", "")).lower()
        if action == "undo":
            svc.gesture_os.air_drawing.undo()
        elif action == "clear":
            svc.gesture_os.air_drawing.clear()
        elif action == "brush":
            svc.gesture_os.air_drawing.set_brush(
                brush_size=payload.get("brush_size"),
                color_hex=payload.get("color_hex"),
            )
        elif action == "save":
            out = svc._runtime_paths.backups_dir / "air_drawing_latest.png"
            saved = svc.gesture_os.air_drawing.save_png(out)
            return {"saved_path": str(saved), **svc.gesture_os.air_drawing.get_state()}
        else:
            raise HTTPException(status_code=400, detail="Unsupported air-drawing action.")
        return svc.gesture_os.air_drawing.get_state()

    @app.get("/api/gesture-os/presentation")
    def get_presentation_state() -> Dict[str, Any]:
        return svc.gesture_os.presentation.get_state()

    @app.get("/api/gesture-os/two-hand-zoom")
    def get_two_hand_zoom_state() -> Dict[str, Any]:
        return svc.gesture_os.two_hand_zoom.get_state()

    # --- Phase 4: ISL Practice Mode & Live Captions ---

    @app.get("/api/isl/practice/state")
    def get_isl_practice_state() -> Dict[str, Any]:
        return svc.isl_practice.get_state()

    @app.post("/api/isl/practice/start")
    def start_isl_practice(payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            letter = str(payload.get("target_letter", "A"))
            return svc.isl_practice.start_session(letter)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/isl/practice/retry")
    def retry_isl_practice() -> Dict[str, Any]:
        try:
            return svc.isl_practice.retry()
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/isl/practice/stop")
    def stop_isl_practice() -> Dict[str, Any]:
        return svc.isl_practice.stop()

    @app.get("/api/isl/captions/state")
    def get_isl_captions_state() -> Dict[str, Any]:
        return svc.live_captions.get_state()

    @app.post("/api/isl/captions/action")
    def isl_captions_action(payload: Dict[str, Any]) -> Dict[str, Any]:
        action = str(payload.get("action", "")).lower()
        if action == "pause":
            svc.live_captions.set_paused(True)
        elif action == "resume":
            svc.live_captions.set_paused(False)
        elif action == "clear":
            svc.live_captions.clear()
        elif action == "speak":
            svc.live_captions.speak()
        elif action == "set_text":
            svc.live_captions.set_text(str(payload.get("value", "")))
        elif action == "apply_suggestion":
            svc.live_captions.apply_suggestion(str(payload.get("value", "")))
        else:
            raise HTTPException(status_code=400, detail="Unsupported captions action.")
        return svc.live_captions.get_state()

    # --- Phase 5: Optional Auto-Lock ---

    @app.get("/api/security/auto-lock")
    def get_auto_lock_state() -> Dict[str, Any]:
        return svc.auto_lock.get_state()

    @app.post("/api/security/auto-lock")
    def configure_auto_lock(payload: Dict[str, Any]) -> Dict[str, Any]:
        svc.auto_lock.configure(
            enabled=payload.get("enabled"),
            inactivity_timeout_sec=payload.get("inactivity_timeout_sec"),
            countdown_sec=payload.get("countdown_sec"),
        )
        return svc.auto_lock.get_state()

    @app.post("/api/security/auto-lock/cancel")
    def cancel_auto_lock() -> Dict[str, Any]:
        svc.auto_lock.cancel_countdown("manual_cancel")
        return svc.auto_lock.get_state()

    # --- Holo Desk Phase 3: Clap Wake-Up & Mic Controls ---

    @app.get("/api/holodesk/state")
    def get_holodesk_state() -> Dict[str, Any]:
        return svc.get_holodesk_state()

    @app.post("/api/holodesk/mic")
    def set_holodesk_mic(payload: Dict[str, Any]) -> Dict[str, Any]:
        enabled = bool(payload.get("enabled", False))
        if enabled:
            svc.clap_detector.enable()
        else:
            svc.clap_detector.disable()
        return svc.get_holodesk_state()

    @app.post("/api/holodesk/wake")
    def wake_holodesk() -> Dict[str, Any]:
        return svc.trigger_holo_wake()

    @app.post("/api/holodesk/sleep")
    def sleep_holodesk() -> Dict[str, Any]:
        svc.voice_assistant.disable()
        return svc.sleep_holo_desk()

    @app.get("/api/holodesk/voice/state")
    def get_holodesk_voice_state() -> Dict[str, Any]:
        return svc.voice_assistant.get_state()

    @app.post("/api/holodesk/voice/enable")
    def enable_holodesk_voice() -> Dict[str, Any]:
        return svc.voice_assistant.enable()

    @app.post("/api/holodesk/voice/disable")
    def disable_holodesk_voice() -> Dict[str, Any]:
        return svc.voice_assistant.disable()

    @app.post("/api/holodesk/voice/command")
    def process_holodesk_voice_command(payload: Dict[str, Any]) -> Dict[str, Any]:
        transcript = str(payload.get("transcript", ""))
        return svc.voice_assistant.process_transcript(transcript)

    # --- Holo Desk Phase 5: Live City Cameras ---

    @app.get("/api/holodesk/cameras")
    def get_holodesk_cameras() -> Dict[str, Any]:
        try:
            cams = load_cameras_config()
            return {"cameras": [asdict(c) for c in cams]}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/api/holodesk/cameras")
    def update_holodesk_cameras(payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            items = [CameraFeedConfig(**c) for c in payload.get("cameras", [])]
            saved = save_cameras_config(items)
            return {"cameras": saved}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Holo Desk Phase 6: System Monitoring ---

    @app.get("/api/holodesk/system-monitor")
    def get_holodesk_system_monitor() -> Dict[str, Any]:
        return svc.get_holodesk_system_monitor()

    # --- Module 8: Analytics & Performance ---

    @app.get("/api/analytics")
    def get_analytics() -> Dict[str, Any]:
        return svc.get_analytics()

    # --- Module 9: User Profiles ---

    @app.get("/api/profiles")
    def list_profiles() -> Dict[str, Any]:
        return svc.list_profiles()

    @app.post("/api/profiles", status_code=201)
    def create_profile(payload: CreateProfileRequest) -> Dict[str, Any]:
        try:
            return svc.create_profile(
                name=payload.name,
                preferred_hand=payload.preferred_hand,
                cursor_sensitivity=payload.cursor_sensitivity,
                recognition_threshold=payload.recognition_threshold,
                theme=payload.theme,
                camera_index=payload.camera_index,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/profiles/{profile_id}/activate")
    def activate_profile(profile_id: str) -> Dict[str, Any]:
        try:
            return svc.activate_profile(profile_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/profiles/{profile_id}")
    def delete_profile(profile_id: str) -> Dict[str, str]:
        try:
            if not svc.delete_profile(profile_id):
                raise HTTPException(status_code=404, detail="Profile not found.")
            return {"status": "deleted", "profile_id": profile_id}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Module 10: Settings & Configuration ---

    @app.get("/api/settings")
    def get_settings() -> Dict[str, Any]:
        return svc.get_settings()

    @app.put("/api/settings")
    def update_settings(payload: Dict[str, Any]) -> Dict[str, Any]:
        return svc.update_settings(payload)

    @app.post("/api/settings/reset")
    def reset_settings() -> Dict[str, Any]:
        return svc.reset_settings()

    # --- Phase 7: Intelligence, Adaptive Learning, Benchmark & Automation ---

    @app.get("/api/intelligence/state")
    def get_intelligence_state() -> Dict[str, Any]:
        return svc.get_intelligence_state()

    @app.post("/api/intelligence/adaptive/opt-in")
    def set_adaptive_opt_in(payload: AdaptiveOptInRequest) -> Dict[str, Any]:
        svc.adaptive_learning.set_opt_in(svc._active_profile_id, payload.enabled)
        return svc.get_intelligence_state()

    @app.post("/api/intelligence/adaptive/feedback")
    def submit_adaptive_feedback(payload: AdaptiveFeedbackRequest) -> Dict[str, Any]:
        try:
            svc.adaptive_learning.record_explicit_correction(
                svc._active_profile_id,
                payload.predicted_gesture,
                payload.corrected_gesture,
                consent_confirmed=payload.consent_confirmed,
            )
            return svc.get_intelligence_state()
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/intelligence/benchmark")
    def run_ai_benchmark(iterations: int = 80) -> Dict[str, Any]:
        try:
            return svc.run_benchmark(iterations=iterations)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/intelligence/automation/rules", status_code=201)
    def add_automation_rule(payload: AutomationRuleRequest) -> Dict[str, Any]:
        try:
            rule = svc.automation.add_rule(
                name=payload.name,
                sequence=payload.sequence,
                action_type=payload.action_type,
                action_param=payload.action_param,
                required_mode=payload.required_mode,
                requires_confirmation=payload.requires_confirmation,
            )
            svc.add_notification("success", "Automation Rule Added", f"Created '{rule.name}'.")
            return asdict(rule)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/intelligence/automation/rules/{rule_id}")
    def delete_automation_rule(rule_id: str) -> Dict[str, str]:
        if not svc.automation.delete_rule(rule_id):
            raise HTTPException(status_code=404, detail="Automation rule not found.")
        return {"status": "deleted", "rule_id": rule_id}

    # --- Phase 8: System Capabilities, DB Health, Backup/Restore, Diagnostics & Updates ---

    @app.get("/api/system/capabilities")
    def system_capabilities(probe_cameras: bool = False) -> Dict[str, Any]:
        return svc.get_system_capabilities(probe_cameras=probe_cameras)

    @app.get("/api/system/db-health")
    def system_db_health() -> Dict[str, Any]:
        return svc.get_db_health()

    @app.post("/api/system/backup")
    def system_backup() -> Dict[str, Any]:
        return svc.create_workspace_backup()

    @app.post("/api/system/restore")
    def system_restore(payload: RestoreBackupRequest) -> Dict[str, Any]:
        try:
            return svc.restore_workspace_backup(
                payload.backup_path, confirm_overwrite=payload.confirm_overwrite
            )
        except BackupError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/system/diagnostics")
    def system_diagnostics() -> Dict[str, Any]:
        return svc.export_diagnostics()

    @app.post("/api/system/update-check")
    def system_update_check(manifest: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        sample_manifest = manifest or {
            "version": svc.config.version,
            "release_notes": "You are running the latest verified GestureAI release.",
            "sha256": "",
        }
        try:
            return svc.check_updates(sample_manifest)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.websocket("/ws/hands")
    async def hands_ws(websocket: WebSocket) -> None:
        raw_host = websocket.headers.get("host")
        raw_origin = websocket.headers.get("origin")
        token = auth.extract_token_from_headers_and_query(
            websocket.headers.get("authorization"),
            websocket.headers.get("x-gestureai-token"),
            websocket.query_params.get("token"),
        )
        if (
            not auth.is_valid_host(raw_host)
            or not auth.is_valid_origin(raw_origin, raw_host)
            or not auth.verify_token(token)
        ):
            await websocket.close(code=1008)
            return

        await websocket.accept()
        loop = asyncio.get_running_loop()
        q = svc.register_hands_subscriber(loop)
        try:
            await websocket.send_json(svc.get_latest_hands_snapshot())
            while True:
                try:
                    snapshot = await asyncio.wait_for(q.get(), timeout=1.0)
                    await websocket.send_json(snapshot)
                except asyncio.TimeoutError:
                    await websocket.send_json(svc.get_latest_hands_snapshot())
        except WebSocketDisconnect:
            return
        finally:
            svc.unregister_hands_subscriber(loop, q)

    @app.websocket("/ws/telemetry")
    async def telemetry_ws(websocket: WebSocket) -> None:
        raw_host = websocket.headers.get("host")
        raw_origin = websocket.headers.get("origin")
        token = auth.extract_token_from_headers_and_query(
            websocket.headers.get("authorization"),
            websocket.headers.get("x-gestureai-token"),
            websocket.query_params.get("token"),
        )
        if (
            not auth.is_valid_host(raw_host)
            or not auth.is_valid_origin(raw_origin, raw_host)
            or not auth.verify_token(token)
        ):
            await websocket.close(code=1008)
            return

        await websocket.accept()
        try:
            await websocket.send_json(svc.get_status())
            while True:
                _ = await websocket.receive_text()
                await websocket.send_json(svc.get_status())
        except WebSocketDisconnect:
            return

    dist_dir = get_runtime_paths().frontend_dist_dir
    if dist_dir.exists():
        index_file = dist_dir / "index.html"

        @app.get("/", include_in_schema=False)
        def serve_dashboard_index() -> HTMLResponse:
            html = index_file.read_text(encoding="utf-8")
            meta_tag = f'<meta name="gestureai-launch-token" content="{auth.token}" />'
            if "</head>" in html:
                html = html.replace("</head>", f"  {meta_tag}\n  </head>", 1)
            else:
                html = meta_tag + html
            return HTMLResponse(content=html, headers={"Cache-Control": "no-store"})

        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="ui")

    return app


app = create_app()
