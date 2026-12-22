"""Entry point for the GestureAI Vision, Recognition, and Custom Studio Engine."""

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
    """Run the real-time dual-hand tracking, recognition, and custom action loop."""
    logger = logging.getLogger(config.app_name)
    logger.info("Starting %s (%s)...", config.app_name, config.version)

    tracker = LandmarkTracker()
    classifier = UnifiedGestureClassifier(config)
    smoother = PredictionSmoother(config.smoothing)
    visualizer = HandVisualizer(config.visualization)
    fps_counter = FPSCounter()

    # Phase 3: Load active custom models & action bindings (no-op if none configured)
    registry = ModelRegistry(
        db_path=config.studio.db_path, models_dir=config.studio.models_dir
    )
    custom_recognizer = CustomGestureRecognizer(registry)
    loaded_models = custom_recognizer.refresh_active_models()
    action_manager = ActionManager(db_path=config.studio.db_path)
    logger.info("Loaded %d active custom gesture model(s).", loaded_models)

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

                raw_output = classifier.classify(tracked_frame, timestamp=ts)
                custom_frame = custom_recognizer.predict(tracked_frame)
                merged_output = custom_recognizer.merge_with_phase2(
                    raw_output, custom_frame
                )
                stabilized = smoother.smooth(merged_output)
                action_manager.process_output(stabilized)
                fps = fps_counter.tick()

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
                )
                cv2.imshow(config.visualization.window_name, annotated)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):  # 'q' or ESC
                    logger.info("Exit requested by user.")
                    break

    except CameraInitializationError as exc:
        logger.error("Camera initialization failed: %s", exc)
        return 1
    except CameraDisconnectedError as exc:
        logger.error("Camera disconnected unexpectedly: %s", exc)
        return 1
    except KeyboardInterrupt:
        logger.info("Interrupted by user (Ctrl+C).")
    finally:
        cv2.destroyAllWindows()
        logger.info("GestureAI shut down cleanly.")

    return 0


def main() -> None:
    """Configure logging and launch GestureAI."""
    configure_logging()
    sys.exit(run_vision_engine())


if __name__ == "__main__":
    main()
