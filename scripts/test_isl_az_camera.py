"""Interactive A-Z camera verification script for the ISL-Vision FFNN model.

Uses GestureAI's own ISLVisionModel loader and MediaPipe Camera/HandDetector/LandmarkTracker
pipeline. Prompts the user through A-Z with 10 separate attempts per letter, saves
all predictions (including UNKNOWN, confidence, and latency), and reports per-letter
accuracy and a confusion matrix.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import DEFAULT_CONFIG  # noqa: E402
from src.camera import Camera  # noqa: E402
from src.isl.isl_vision_model import ISLVisionModel, LABELS  # noqa: E402
from src.tracking import LandmarkTracker  # noqa: E402
from src.vision import HandDetector, HandVisualizer  # noqa: E402

ATTEMPTS_PER_LETTER = 10
OUTPUT_PATH = ROOT / "logs" / "isl_az_camera_results.json"


def build_report(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute per-letter accuracy and confusion matrix from recorded attempts."""
    per_letter: Dict[str, Dict[str, Any]] = {}
    pred_labels = list(LABELS) + ["UNKNOWN"]
    matrix: Dict[str, Dict[str, int]] = {
        expected: {pred: 0 for pred in pred_labels} for expected in LABELS
    }

    for rec in records:
        exp = rec["expected"]
        pred = rec["predicted"] if rec["predicted"] in pred_labels else "UNKNOWN"
        matrix[exp][pred] += 1

    for letter in LABELS:
        rows = [r for r in records if r["expected"] == letter]
        correct = sum(1 for r in rows if r["predicted"] == letter)
        unknown = sum(1 for r in rows if r["predicted"] == "UNKNOWN")
        total = len(rows)
        per_letter[letter] = {
            "attempts": total,
            "correct": correct,
            "unknown": unknown,
            "accuracy": round(correct / total, 4) if total else 0.0,
            "avg_confidence": round(
                sum(r["confidence"] for r in rows) / total, 4
            )
            if total
            else 0.0,
            "avg_latency_ms": round(
                sum(r["latency_ms"] for r in rows) / total, 3
            )
            if total
            else 0.0,
        }

    total_attempts = len(records)
    total_correct = sum(1 for r in records if r["predicted"] == r["expected"])
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_attempts": total_attempts,
        "total_correct": total_correct,
        "overall_accuracy": round(total_correct / total_attempts, 4) if total_attempts else 0.0,
        "per_letter": per_letter,
        "confusion_matrix": matrix,
        "records": records,
    }


def main() -> int:
    model = ISLVisionModel()
    print("Loading ISL-Vision A-Z model (with SHA-256 verification)...")
    model.load()
    print(f"Loaded: {model.get_status()['status']}")
    print("Controls in webcam window: [SPACE] Capture attempt | [Q / ESC] Abort")

    tracker = LandmarkTracker()
    visualizer = HandVisualizer(DEFAULT_CONFIG.visualization)
    records: List[Dict[str, Any]] = []

    with (
        Camera(DEFAULT_CONFIG.camera) as camera,
        HandDetector(DEFAULT_CONFIG.hand_detection) as detector,
    ):
        for letter in LABELS:
            attempt = 1
            while attempt <= ATTEMPTS_PER_LETTER:
                frame = camera.read_frame()
                h, w = frame.shape[:2]
                detected = detector.detect(frame)
                tracked = tracker.extract(detected, w, h)
                pred = model.predict(tracked)

                annotated = visualizer.render(
                    frame, tracked, fps=0.0, camera_status="ISL-VISION A-Z TEST"
                )
                cv2.putText(
                    annotated,
                    f"Sign '{letter}' | Attempt {attempt}/{ATTEMPTS_PER_LETTER} | Press SPACE to record",
                    (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                )
                cv2.putText(
                    annotated,
                    f"Live: {pred.letter} ({pred.confidence:.0%}) [{pred.status}] hands={pred.hand_count} {pred.inference_latency_ms:.1f}ms",
                    (12, 62),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                )
                cv2.imshow("GestureAI - ISL-Vision A-Z Camera Test", annotated)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    print("Aborted by user.")
                    cv2.destroyAllWindows()
                    if records:
                        report = build_report(records)
                        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
                        OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
                        print(f"Saved partial {len(records)} attempts to {OUTPUT_PATH}")
                    return 1
                if key == 32:  # SPACE
                    records.append(
                        {
                            "expected": letter,
                            "attempt": attempt,
                            "predicted": pred.letter,
                            "confidence": round(pred.confidence, 4),
                            "latency_ms": pred.inference_latency_ms,
                            "status": pred.status,
                            "hand_count": pred.hand_count,
                        }
                    )
                    print(
                        f"[{letter} #{attempt:02d}] predicted={pred.letter} conf={pred.confidence:.3f} "
                        f"latency={pred.inference_latency_ms:.2f}ms status={pred.status}"
                    )
                    attempt += 1

    cv2.destroyAllWindows()
    report = build_report(records)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {len(records)} attempts to {OUTPUT_PATH}")
    print(f"Overall Accuracy: {report['overall_accuracy']:.2%} ({report['total_correct']}/{report['total_attempts']})")
    for letter in LABELS:
        st = report["per_letter"][letter]
        print(f"  {letter}: {st['correct']}/{st['attempts']} ({st['accuracy']:.0%}) | unknown={st['unknown']} | avg_lat={st['avg_latency_ms']}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
