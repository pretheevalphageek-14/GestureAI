"""Entry point for the GestureAI Phase 2 Intelligent Gesture Recognition Engine."""

import logging
import sys
import time

import cv2

from config.settings import AppConfig, DEFAULT_CONFIG
from src.camera import Camera, CameraDisconnectedError, CameraInitializationError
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
    """Run the real-time dual-hand tracking and gesture recognition loop."""
    logger = logging.getLogger(config.app_name)
    logger.info("Starting %s (%s)...", config.app_name, config.version)

    tracker = LandmarkTracker()
    classifier = UnifiedGestureClassifier(config)
    smoother = PredictionSmoother(config.smoothing)
    visualizer = HandVisualizer(config.visualization)
    fps_counter = FPSCounter()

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
                raw_output = classifier.classify(
                    tracked_frame, timestamp=time.perf_counter()
                )
                stabilized = smoother.smooth(raw_output)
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
