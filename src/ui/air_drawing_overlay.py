"""Transparent PySide6 Air Drawing overlay that never steals window focus."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QApplication, QWidget

from src.gesture_os.air_drawing import AirDrawingController


class AirDrawingOverlay(QWidget):
    """Fullscreen transparent, click-through PySide6 overlay for Air Drawing."""

    def __init__(
        self,
        controller: AirDrawingController,
        poll_interval_ms: int = 33,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self.setWindowTitle("GestureAI Air Drawing")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.WindowTransparentForInput
        )
        self._timer = QTimer(self)
        self._timer.setInterval(poll_interval_ms)
        self._timer.timeout.connect(self._sync)

    def start_polling(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is not None:
            self.setGeometry(screen.availableGeometry())
        if not self._timer.isActive():
            self._timer.start()

    def stop_polling(self) -> None:
        if self._timer.isActive():
            self._timer.stop()
        self.hide()

    def _sync(self) -> None:
        state = self._controller.get_state()
        should_show = bool(state.get("active", False))
        if should_show and not self.isVisible():
            self.show()
        elif not should_show and self.isVisible():
            self.hide()
        if self.isVisible():
            self.update()

    def paintEvent(self, event: object) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())

        strokes = [*self._controller.strokes]
        if self._controller._active_stroke is not None:
            strokes.append(self._controller._active_stroke)

        for stroke in strokes:
            if not stroke.points:
                continue
            pen = QPen(QColor(stroke.color_hex), float(stroke.brush_size))
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)

            path = QPainterPath(QPointF(stroke.points[0][0] * w, stroke.points[0][1] * h))
            for px, py in stroke.points[1:]:
                path.lineTo(px * w, py * h)
            painter.drawPath(path)
