"""Entry point for GestureAI (Vision, Recognition, Custom Studio, Gesture OS, and ISL)."""

import logging
import sys
import time

import cv2

from config.settings import AppConfig, DEFAULT_CONFIG
from src.camera import Camera, CameraDisconnectedError, CameraInitializationError
from src.custom_gestures import (
    ActionManager,
    CustomGestureRecognizer,
    ModelRegistry,
)
from src.gesture_os import GestureOSEngine, GestureOSError, OSExecutionState
from src.isl import ISLTranslationPipeline
from src.recognition import PredictionSmoother, UnifiedGestureClassifier
from src.tracking import LandmarkTracker
from src.utils import FPSCounter
from src.vision import HandDetector, HandVisualizer


def configure_logging(level: str = DEFAULT_CONFIG.log_level) -> None:
    """Configure application-wide logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )


def run_vision_engine(config: AppConfig = DEFAULT_CONFIG) -> int:
    """Run the real-time dual-hand tracking, recognition, Gesture OS, and ISL loop."""
    logger = logging.getLogger(config.app_name)
    logger.info("Starting %s (%s)...", config.app_name, config.version)

    tracker = LandmarkTracker()
    classifier = UnifiedGestureClassifier(config)
    smoother = PredictionSmoother(config.smoothing)
    visualizer = HandVisualizer(config.visualization)
    fps_counter = FPSCounter()

    # Phase 3: Custom Gesture Studio runtime
    registry = ModelRegistry(
        db_path=config.studio.db_path, models_dir=config.studio.models_dir
    )
    custom_recognizer = CustomGestureRecognizer(registry)
    loaded_models = custom_recognizer.refresh_active_models()
    action_manager = ActionManager(db_path=config.studio.db_path)

    # Phase 4: Gesture OS Engine (disabled by default on startup for safety)
    gesture_os = GestureOSEngine(config=config.gesture_os)

    # Phase 5: ISL Translation Pipeline (toggleable via 'I')
    isl_pipeline = ISLTranslationPipeline(config=config.isl, visualizer=visualizer)
    isl_mode = False

    logger.info(
        "Loaded %d custom model(s). Keys: [O] Toggle OS | [I] Toggle ISL | [X] E-Stop | [Q] Quit.",
        loaded_models,
    )

    try:
        with (
            Camera(config.camera) as camera,
            HandDetector(config.hand_detection) as detector,
        ):
            logger.info("GestureAI running. Press 'q' or ESC to quit.")
            while True:
                frame = camera.read_frame()
                frame_h, frame_w = frame.shape[:2]

                detected_hands = detector.detect(frame)
                tracked_frame = tracker.extract(detected_hands, frame_w, frame_h)
                ts = time.perf_counter()
                fps = fps_counter.tick()

                if isl_mode:
                    payload = isl_pipeline.process_frame(tracked_frame, timestamp=ts)
                    annotated = isl_pipeline.render_frame(
                        frame, tracked_frame, payload, fps=fps
                    )
                else:
                    raw_output = classifier.classify(tracked_frame, timestamp=ts)
                    custom_frame = custom_recognizer.predict(tracked_frame)
                    merged_output = custom_recognizer.merge_with_phase2(
                        raw_output, custom_frame
                    )
                    stabilized = smoother.smooth(merged_output)
                    action_manager.process_output(stabilized)
                    gesture_os.process_frame(stabilized, tracked_frame)

                    for event in stabilized.events:
                        logger.info(
                            "Gesture %s | %s: %s (conf=%.2f)",
                            event.event_type.upper(),
                            event.target,
                            event.gesture,
                            event.confidence,
                        )

                    annotated = visualizer.render(
                        frame,
                        tracked_frame,
                        fps=fps,
                        camera_status="CONNECTED",
                        gesture_output=stabilized,
                        os_status=gesture_os.dispatcher.state.value,
                    )

                cv2.imshow(config.visualization.window_name, annotated)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    logger.info("Exit requested by user.")
                    break
                if key in (ord("i"), ord("I")):
                    isl_mode = not isl_mode
                    if isl_mode and gesture_os.dispatcher.state == OSExecutionState.ACTIVE:
                        gesture_os.safety.master_disable()
                    logger.info("ISL Translation Mode: %s", "ON" if isl_mode else "OFF")
                elif isl_mode and key in (ord("c"), ord("C")):
                    spoken = isl_pipeline.confirm_and_speak()
                    if spoken:
                        logger.info("ISL Confirmed & Spoken: %s", spoken)
                elif isl_mode and key == 8:  # Backspace
                    isl_pipeline.translator.backspace()
                elif isl_mode and key == 32:  # Space
                    isl_pipeline.translator.insert_space()
                elif key in (ord("o"), ord("O")) and not isl_mode:
                    if gesture_os.dispatcher.state == OSExecutionState.ACTIVE:
                        gesture_os.safety.master_disable()
                    else:
                        try:
                            gesture_os.safety.master_enable()
                        except GestureOSError as exc:
                            logger.warning("Cannot enable Gesture OS: %s", exc)
                elif key in (ord("x"), ord("X")):
                    gesture_os.safety.trigger_emergency_stop("Keyboard emergency stop")
                elif key in (ord("r"), ord("R")):
                    gesture_os.dispatcher.reset_emergency_stop()

    except CameraInitializationError as exc:
        logger.error("Camera initialization failed: %s", exc)
        return 1
    except CameraDisconnectedError as exc:
        logger.error("Camera disconnected unexpectedly: %s", exc)
        return 1
    except KeyboardInterrupt:
        logger.info("Interrupted by user (Ctrl+C).")
    finally:
        gesture_os.safety.master_disable()
        isl_pipeline.stop_speech()
        cv2.destroyAllWindows()
        logger.info("GestureAI shut down cleanly.")

    return 0


def main() -> None:
    """Configure logging and launch GestureAI."""
    configure_logging()
    sys.exit(run_vision_engine())


if __name__ == "__main__":
    main()
