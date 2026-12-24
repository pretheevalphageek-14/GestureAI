"""Air Drawing engine: index-finger draw, open-palm erase, undo, clear, and local save."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.gesture_os.mode_manager import InteractionMode, InteractionModeManager
from src.gesture_os.os_core import GestureOSDispatcher, OSExecutionState
from src.recognition.prediction_smoother import StabilizedGestureOutput
from src.tracking.landmark_tracker import TrackedHandsFrame


@dataclass
class Stroke:
    """Single continuous smoothed drawing stroke."""

    color_hex: str
    brush_size: int
    points: List[Tuple[float, float]] = field(default_factory=list)


class AirDrawingController:
    """Local Air Drawing state machine isolated via InteractionMode.AIR_DRAWING."""

    def __init__(
        self,
        dispatcher: GestureOSDispatcher,
        mode_manager: InteractionModeManager,
        controlling_hand: str = "Right",
        brush_size: int = 5,
        color_hex: str = "#38BDF8",
        erase_radius: float = 0.06,
        smoothing_alpha: float = 0.45,
    ) -> None:
        self._dispatcher = dispatcher
        self._mode_manager = mode_manager
        self.controlling_hand = controlling_hand
        self.brush_size = max(1, min(32, int(brush_size)))
        self.color_hex = color_hex
        self.erase_radius = erase_radius
        self.smoothing_alpha = smoothing_alpha

        self.strokes: List[Stroke] = []
        self._active_stroke: Optional[Stroke] = None
        self._smoothed_xy: Optional[Tuple[float, float]] = None

        self._mode_manager.register_cancel_hook(
            InteractionMode.AIR_DRAWING, self._on_mode_cancelled
        )

    def _on_mode_cancelled(self, reason: str) -> None:
        self._finish_stroke()
        self._smoothed_xy = None

    def _finish_stroke(self) -> None:
        if self._active_stroke is not None and len(self._active_stroke.points) >= 1:
            self.strokes.append(self._active_stroke)
        self._active_stroke = None

    def undo(self) -> bool:
        self._finish_stroke()
        if self.strokes:
            self.strokes.pop()
            return True
        return False

    def clear(self) -> None:
        self._active_stroke = None
        self.strokes.clear()
        self._smoothed_xy = None

    def set_brush(self, brush_size: Optional[int] = None, color_hex: Optional[str] = None) -> None:
        if brush_size is not None:
            self.brush_size = max(1, min(32, int(brush_size)))
        if color_hex is not None and color_hex.startswith("#") and len(color_hex) in (4, 7):
            self.color_hex = color_hex

    def save_png(self, output_path: Path, width: int = 1280, height: int = 720) -> Path:
        """Render current strokes to a local PNG image without network calls."""
        canvas = np.zeros((height, width, 4), dtype=np.uint8)
        all_strokes = [*self.strokes]
        if self._active_stroke is not None:
            all_strokes.append(self._active_stroke)

        for stroke in all_strokes:
            hex_c = stroke.color_hex.lstrip("#")
            if len(hex_c) == 3:
                hex_c = "".join(c * 2 for c in hex_c)
            r, g, b = int(hex_c[0:2], 16), int(hex_c[2:4], 16), int(hex_c[4:6], 16)
            color_bgra = (b, g, r, 255)
            pts = [(int(px * width), int(py * height)) for px, py in stroke.points]
            for i in range(1, len(pts)):
                cv2.line(canvas, pts[i - 1], pts[i], color_bgra, stroke.brush_size, cv2.LINE_AA)
            if len(pts) == 1:
                cv2.circle(canvas, pts[0], max(1, stroke.brush_size // 2), color_bgra, -1)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), canvas)
        return output_path

    def process_frame(
        self,
        stabilized: StabilizedGestureOutput,
        tracked_frame: TrackedHandsFrame,
    ) -> Dict[str, object]:
        if (
            self._dispatcher.state != OSExecutionState.ACTIVE
            or self._mode_manager.active_mode != InteractionMode.AIR_DRAWING
        ):
            self._finish_stroke()
            return self.get_state()

        hand = next(
            (h for h in tracked_frame.hands if h.handedness == self.controlling_hand),
            None,
        )
        gesture = (
            stabilized.right_gesture if self.controlling_hand == "Right" else stabilized.left_gesture
        ) or "none"

        if hand is None:
            self._finish_stroke()
            self._smoothed_xy = None
            return self.get_state()

        ix, iy = float(hand.landmarks[8].x), float(hand.landmarks[8].y)
        if self._smoothed_xy is None:
            sx, sy = ix, iy
        else:
            a = self.smoothing_alpha
            sx = a * ix + (1.0 - a) * self._smoothed_xy[0]
            sy = a * iy + (1.0 - a) * self._smoothed_xy[1]
        self._smoothed_xy = (sx, sy)

        if gesture == "pointing":
            if self._active_stroke is None:
                self._active_stroke = Stroke(
                    color_hex=self.color_hex,
                    brush_size=self.brush_size,
                    points=[(sx, sy)],
                )
            else:
                self._active_stroke.points.append((sx, sy))
        elif gesture == "open_palm":
            self._finish_stroke()
            # Erase any strokes with points near palm center (landmark 9)
            px, py = float(hand.landmarks[9].x), float(hand.landmarks[9].y)
            r2 = self.erase_radius * self.erase_radius
            self.strokes = [
                s
                for s in self.strokes
                if not any(((pt[0] - px) ** 2 + (pt[1] - py) ** 2) <= r2 for pt in s.points)
            ]
        else:
            self._finish_stroke()

        return self.get_state()

    def get_state(self) -> Dict[str, object]:
        return {
            "active": self._mode_manager.active_mode == InteractionMode.AIR_DRAWING,
            "stroke_count": len(self.strokes) + (1 if self._active_stroke else 0),
            "brush_size": self.brush_size,
            "color_hex": self.color_hex,
            "cursor_xy": list(self._smoothed_xy) if self._smoothed_xy else None,
        }
