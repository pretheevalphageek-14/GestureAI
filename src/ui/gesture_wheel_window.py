"""Futuristic translucent radial Gesture Wheel overlay built with PySide6."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional

from PySide6.QtCore import (
    QEasingCurve,
    QPointF,
    QPropertyAnimation,
    QRectF,
    Qt,
    QTimer,
    Property,
)
from PySide6.QtGui import (
    QColor,
    QConicalGradient,
    QFont,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QApplication, QWidget


class GestureWheelWindow(QWidget):
    """Transparent, frameless, always-on-top, non-focus-stealing radial wheel."""

    def __init__(
        self,
        state_provider: Callable[[], Dict[str, Any]],
        poll_interval_ms: int = 33,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._state_provider = state_provider
        self._state: Dict[str, Any] = {}
        self._open_progress: float = 0.0
        self._pinch_pulse: float = 0.0

        self.setWindowTitle("GestureAI Wheel")
        self.setFixedSize(640, 640)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.WindowTransparentForInput
        )

        self._anim = QPropertyAnimation(self, b"openProgress", self)
        self._anim.setDuration(220)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.finished.connect(self._on_anim_finished)

        self._timer = QTimer(self)
        self._timer.setInterval(poll_interval_ms)
        self._timer.timeout.connect(self.sync_from_backend)

    def get_open_progress(self) -> float:
        return self._open_progress

    def set_open_progress(self, value: float) -> None:
        self._open_progress = max(0.0, min(1.0, float(value)))
        self.update()

    openProgress = Property(float, get_open_progress, set_open_progress)

    def start_polling(self) -> None:
        if not self._timer.isActive():
            self._timer.start()

    def stop_polling(self) -> None:
        if self._timer.isActive():
            self._timer.stop()
        self.hide()

    def _center_on_screen(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        self.move(
            geo.x() + (geo.width() - self.width()) // 2,
            geo.y() + (geo.height() - self.height()) // 2,
        )

    def sync_from_backend(self) -> None:
        """Pull latest GestureWheelController state without blocking camera thread."""
        try:
            self._state = self._state_provider() or {}
        except Exception:
            return

        should_open = bool(self._state.get("is_open", False))
        if should_open and not self.isVisible():
            self._center_on_screen()
            self.show()
            self._anim.stop()
            self._anim.setStartValue(self._open_progress)
            self._anim.setEndValue(1.0)
            self._anim.start()
        elif not should_open and self.isVisible() and self._anim.endValue() != 0.0:
            self._anim.stop()
            self._anim.setStartValue(self._open_progress)
            self._anim.setEndValue(0.0)
            self._anim.start()

        if self._state.get("last_selected_item_id"):
            self._pinch_pulse = min(1.0, self._pinch_pulse + 0.25)
        else:
            self._pinch_pulse = max(0.0, self._pinch_pulse - 0.12)

        if self.isVisible():
            self.update()

    def _on_anim_finished(self) -> None:
        if self._open_progress <= 0.01 and not self._state.get("is_open", False):
            self.hide()

    def paintEvent(self, event: object) -> None:  # noqa: N802
        if self._open_progress <= 0.01:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setOpacity(self._open_progress)

        cx = self.width() / 2.0
        cy = self.height() / 2.0
        scale = 0.82 + 0.18 * self._open_progress
        painter.translate(cx, cy)
        painter.scale(scale, scale)

        cfg = self._state.get("config", {})
        main_ring: List[Dict[str, Any]] = [
            i for i in cfg.get("main_ring", []) if i.get("enabled", True)
        ]
        outer_ring: List[Dict[str, Any]] = [
            i for i in cfg.get("outer_ring", []) if i.get("enabled", True)
        ]
        highlighted_id = self._state.get("highlighted_item_id")

        outer_r = 210.0
        inner_r = 78.0

        # Translucent dark glass backdrop
        glass = QRadialGradient(QPointF(0, 0), outer_r + 24)
        glass.setColorAt(0.0, QColor(14, 18, 28, 230))
        glass.setColorAt(0.75, QColor(10, 14, 22, 215))
        glass.setColorAt(1.0, QColor(8, 10, 16, 175))
        painter.setBrush(glass)
        painter.setPen(QPen(QColor(255, 255, 255, 42), 1.4))
        painter.drawEllipse(QPointF(0, 0), outer_r, outer_r)

        # Six main application sectors
        n_sectors = max(1, len(main_ring))
        sweep_deg = 360.0 / n_sectors
        rect = QRectF(-outer_r, -outer_r, outer_r * 2.0, outer_r * 2.0)

        for idx, item in enumerate(main_ring):
            start_deg = idx * sweep_deg
            is_hi = item.get("id") == highlighted_id

            path = QPainterPath()
            path.moveTo(0, 0)
            path.arcTo(rect, -start_deg, -sweep_deg)
            path.closeSubpath()

            if is_hi:
                accent = QColor(item.get("color", "#38BDF8"))
                accent.setAlpha(95)
                painter.fillPath(path, accent)
            else:
                painter.fillPath(path, QColor(255, 255, 255, 8))

            # Thin radial separator
            rad = math.radians(start_deg)
            painter.setPen(QPen(QColor(255, 255, 255, 36), 1.0))
            painter.drawLine(
                QPointF(inner_r * math.cos(rad), inner_r * math.sin(rad)),
                QPointF(outer_r * math.cos(rad), outer_r * math.sin(rad)),
            )

            # Sector label
            mid_rad = math.radians(start_deg + sweep_deg / 2.0)
            label_r = (inner_r + outer_r) / 2.0
            lx = label_r * math.cos(mid_rad)
            ly = label_r * math.sin(mid_rad)
            painter.setPen(QColor(255, 255, 255, 245 if is_hi else 185))
            font = QFont("Inter", 10, QFont.Weight.DemiBold if is_hi else QFont.Weight.Normal)
            painter.setFont(font)
            painter.drawText(
                QRectF(lx - 55, ly - 16, 110, 32),
                Qt.AlignmentFlag.AlignCenter,
                str(item.get("label", "")),
            )

        # Floating outer shortcut bubbles
        bubble_ring_r = 266.0
        n_bubbles = max(1, len(outer_ring))
        for idx, item in enumerate(outer_ring):
            ang = math.radians((idx + 0.5) * (360.0 / n_bubbles))
            bx = bubble_ring_r * math.cos(ang)
            by = bubble_ring_r * math.sin(ang)
            is_hi = item.get("id") == highlighted_id

            painter.setBrush(
                QColor(56, 189, 248, 90) if is_hi else QColor(12, 16, 24, 210)
            )
            painter.setPen(
                QPen(
                    QColor(255, 255, 255, 210 if is_hi else 55),
                    1.6 if is_hi else 1.0,
                )
            )
            painter.drawEllipse(QPointF(bx, by), 32.0, 32.0)
            painter.setPen(QColor(255, 255, 255, 235 if is_hi else 180))
            painter.setFont(QFont("Inter", 8, QFont.Weight.Medium))
            painter.drawText(
                QRectF(bx - 30, by - 12, 60, 24),
                Qt.AlignmentFlag.AlignCenter,
                str(item.get("label", "")),
            )

        # Central glowing multicolour orb
        orb_r = inner_r - 10.0 + self._pinch_pulse * 6.0
        conical = QConicalGradient(QPointF(0, 0), 45.0)
        conical.setColorAt(0.0, QColor(56, 189, 248, 220))
        conical.setColorAt(0.35, QColor(168, 85, 247, 220))
        conical.setColorAt(0.7, QColor(34, 211, 238, 220))
        conical.setColorAt(1.0, QColor(56, 189, 248, 220))

        painter.setBrush(QColor(10, 14, 22, 240))
        painter.setPen(QPen(conical, 3.0))
        painter.drawEllipse(QPointF(0, 0), orb_r, orb_r)

        # Hand position indicator inside central orb
        ox, oy = self._state.get("orb_offset_xy", [0.0, 0.0])
        ix = float(ox) * (orb_r * 0.55)
        iy = float(oy) * (orb_r * 0.55)
        painter.setBrush(QColor(255, 255, 255, 230))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(ix, iy), 6.0, 6.0)

        # Pending confirmation banner (e.g. Lock)
        pending = self._state.get("pending_confirmation")
        if pending:
            painter.setPen(QColor(244, 63, 94, 245))
            painter.setFont(QFont("Inter", 9, QFont.Weight.Bold))
            painter.drawText(
                QRectF(-120, -18, 240, 36),
                Qt.AlignmentFlag.AlignCenter,
                f"CONFIRM: {pending.get('label', '')}",
            )
