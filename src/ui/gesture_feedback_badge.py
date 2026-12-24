"""Compact PySide6 Gesture Feedback Badge displaying live backend state."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget


class GestureFeedbackBadge(QWidget):
    """Non-focus-stealing floating HUD badge showing real recognition and OS state."""

    def __init__(
        self,
        state_provider: Callable[[], Dict[str, Any]],
        poll_interval_ms: int = 100,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._state_provider = state_provider
        self._state: Dict[str, Any] = {}

        self.setWindowTitle("GestureAI Feedback Badge")
        self.setFixedSize(290, 92)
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
        self._timer.timeout.connect(self.sync_from_backend)

    def start_polling(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            self.move(geo.x() + geo.width() - self.width() - 20, geo.y() + 20)
        self.show()
        if not self._timer.isActive():
            self._timer.start()

    def stop_polling(self) -> None:
        if self._timer.isActive():
            self._timer.stop()
        self.hide()

    def sync_from_backend(self) -> None:
        try:
            self._state = self._state_provider() or {}
            self.update()
        except Exception:
            pass

    def paintEvent(self, event: object) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        painter.setBrush(QColor(10, 12, 16, 225))
        estop = bool(self._state.get("emergency_stopped", False))
        border_color = QColor(244, 63, 94, 210) if estop else QColor(255, 255, 255, 45)
        painter.setPen(QPen(border_color, 1.2))
        painter.drawRoundedRect(rect, 10.0, 10.0)

        gesture = str(self._state.get("gesture", "none"))
        conf = float(self._state.get("confidence", 0.0))
        mode = str(self._state.get("active_mode", "virtual_mouse"))
        os_state = str(self._state.get("os_state", "disabled")).upper()

        painter.setPen(QColor(255, 255, 255, 235))
        painter.setFont(QFont("Inter", 10, QFont.Weight.DemiBold))
        painter.drawText(QRectF(14, 10, 190, 22), Qt.AlignmentFlag.AlignLeft, f"GESTURE: {gesture}")

        painter.setPen(QColor(148, 163, 184, 230))
        painter.setFont(QFont("Consolas", 9))
        painter.drawText(QRectF(200, 12, 76, 20), Qt.AlignmentFlag.AlignRight, f"{conf * 100:.0f}%")

        painter.setPen(QColor(203, 213, 225, 220))
        painter.setFont(QFont("Consolas", 8))
        painter.drawText(QRectF(14, 38, 260, 18), Qt.AlignmentFlag.AlignLeft, f"MODE: {mode}")

        status_color = (
            QColor(244, 63, 94, 240)
            if estop
            else (QColor(56, 189, 248, 240) if os_state == "ACTIVE" else QColor(148, 163, 184, 220))
        )
        painter.setPen(status_color)
        painter.drawText(
            QRectF(14, 60, 260, 18),
            Qt.AlignmentFlag.AlignLeft,
            f"OS: {'EMERGENCY STOP' if estop else os_state}",
        )
