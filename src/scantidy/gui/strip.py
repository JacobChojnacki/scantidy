"""The slice strip: every slice drawn where it lies in the body. A missing slice is a hole."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QSizePolicy, QWidget

from scantidy.geometry import usual_step
from scantidy.gui import theme
from scantidy.model import Series


def paint_strip(painter: QPainter, area: QRectF, series: Series, at: float | None = None, single: bool = False) -> None:
    """Draw all slices from first to last, one by one if `single`. `at` marks the shown position (0 to 1)."""
    colours = theme.current()
    painter.setPen(Qt.PenStyle.NoPen)
    offsets = series.offsets
    if len(offsets) < 2:
        painter.setBrush(QColor(colours.slice))
        painter.drawRect(QRectF(area.x(), area.y(), min(3.0, area.width()), area.height()))
    else:
        step: float = usual_step(offsets) or (offsets[-1] - offsets[0]) / (len(offsets) - 1)
        scale = area.width() / (offsets[-1] - offsets[0] + step)
        width = step * scale
        gap = 1.0 if single and width >= 3 else 0.0
        painter.setBrush(QColor(colours.slice))
        if gap:
            for offset in offsets:
                painter.drawRect(QRectF(area.x() + (offset - offsets[0]) * scale, area.y(), max(1.0, width - gap), area.height()))
        else:
            start = offsets[0]
            for low, high in [*series.gaps, (offsets[-1], offsets[-1])]:
                painter.drawRect(QRectF(area.x() + (start - offsets[0]) * scale, area.y(), (low - start + step) * scale, area.height()))
                start = high
        painter.setBrush(QColor(colours.problem))
        for low, high in series.gaps:
            left = area.x() + (low - offsets[0] + step) * scale
            size = max(2.0, (high - low - step) * scale - gap)
            painter.drawRect(QRectF(left, area.y() + area.height() - 3, size, 3))
    if at is not None:
        painter.setBrush(QColor(colours.ink))
        painter.drawRect(QRectF(area.x() + at * (area.width() - 3), area.y() - 4, 3, area.height() + 8))


class SliceStrip(QWidget):
    """The strip as a slider: click, drag, or use the arrow keys."""

    moved = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.series: Series | None = None
        self.count, self.index = 0, 0
        self.setFixedHeight(30)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("Slices")
        self.setToolTip("Drag to move through the slices")

    def show_series(self, series: Series, count: int, index: int) -> None:
        self.series, self.count, self.index = series, count, index
        self.setVisible(count > 1)
        self.update()

    @property
    def offsets(self) -> list[float]:
        return self.series.offsets if self.series else []

    def by_position(self) -> bool:
        return len(self.offsets) == self.count > 1

    def go(self, index: int) -> None:
        index = max(0, min(self.count - 1, index))
        if index != self.index:
            self.index = index
            self.moved.emit(index)
            self.update()

    def share(self) -> float:
        if self.by_position():
            offsets = self.offsets
            return (offsets[self.index] - offsets[0]) / (offsets[-1] - offsets[0])
        return self.index / max(1, self.count - 1)

    def paintEvent(self, event) -> None:
        if not self.series:
            return
        painter = QPainter(self)
        area = QRectF(1, 8, self.width() - 2, self.height() - 16)
        if self.by_position():
            paint_strip(painter, area, self.series, self.share(), single=True)
        else:
            painter.fillRect(area, QColor(theme.current().slice))
            painter.fillRect(QRectF(1 + self.share() * (area.width() - 3), 4, 3, self.height() - 8), QColor(theme.current().ink))
        if self.hasFocus():
            painter.setPen(QColor(theme.current().accent))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

    def mousePressEvent(self, event) -> None:
        self.mouseMoveEvent(event)

    def mouseMoveEvent(self, event) -> None:
        share = max(0.0, min(1.0, event.position().x() / max(1, self.width())))
        if self.by_position():
            offsets = self.offsets
            wanted = offsets[0] + share * (offsets[-1] - offsets[0])
            self.go(min(range(self.count), key=lambda i: abs(offsets[i] - wanted)))
        else:
            self.go(round(share * (self.count - 1)))

    def keyPressEvent(self, event) -> None:
        keys = Qt.Key
        jump = {keys.Key_Left: -1, keys.Key_Down: -1, keys.Key_Right: 1, keys.Key_Up: 1, keys.Key_PageUp: 10, keys.Key_PageDown: -10}
        if event.key() in jump:
            self.go(self.index + jump[event.key()])
        elif event.key() in (keys.Key_Home, keys.Key_End):
            self.go(0 if event.key() == keys.Key_Home else self.count - 1)
        else:
            super().keyPressEvent(event)
