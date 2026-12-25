"""Small parts that every page of the window uses."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QComboBox, QLabel, QLayout, QMenu, QPushButton, QWidget

from scantidy.gui import theme


def label(text: str = "", role: str = "", wrap: bool = True) -> QLabel:
    made = QLabel(text)
    made.setProperty("role", role)
    made.setWordWrap(wrap)
    made.setTextFormat(Qt.TextFormat.PlainText)  # text from files is never treated as HTML
    return made


def paint_arrow(widget: QWidget, right: float) -> None:
    painter = QPainter(widget)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(widget.palette().text().color(), 1.5))
    x, y = widget.width() - right, widget.height() / 2 - 2
    painter.drawPolyline([QPointF(x, y), QPointF(x + 4, y + 4), QPointF(x + 8, y)])


class DropDown(QComboBox):
    """A list to choose from, with an arrow that shows it is one."""

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        paint_arrow(self, 18)


class MenuButton(QPushButton):
    """A button that opens a menu, with the same arrow."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.setProperty("role", "filter")

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        paint_arrow(self, 18)


class StayingMenu(QMenu):
    """Stays open while values are ticked: often more than one is wanted."""

    def mouseReleaseEvent(self, event) -> None:
        action = self.activeAction()
        if action and action.isEnabled() and action.isCheckable():
            action.trigger()
        else:
            super().mouseReleaseEvent(event)


def button(text: str, role: str = "", action=None) -> QPushButton:
    made = QPushButton(text)
    made.setProperty("role", role)
    if role == "link":
        made.setCursor(Qt.CursorShape.PointingHandCursor)
    if action:
        made.clicked.connect(lambda *_: action())
    return made


def empty(layout: QLayout) -> None:
    """Remove everything from a layout."""
    while item := layout.takeAt(0):
        if widget := item.widget():
            widget.hide()
            widget.deleteLater()


def paint_sign(painter: QPainter, x: float, y: float, level: str) -> None:
    """A triangle for a problem, a dot for a remark, a tick for what is fine. The shape says it as well, not only the colour."""
    t = theme.current()
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    if level == "problem":
        painter.setBrush(QColor(t.problem))
        painter.drawPolygon([QPointF(x + 5, y - 5), QPointF(x + 10.5, y + 4.5), QPointF(x - 0.5, y + 4.5)])
    elif level == "note":
        painter.setBrush(QColor(t.note))
        painter.drawEllipse(QRectF(x + 1.5, y - 3.5, 7, 7))
    elif level == "fine":
        painter.setPen(QPen(QColor(t.accent), 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.drawPolyline([QPointF(x + 1, y), QPointF(x + 4, y + 3.5), QPointF(x + 10, y - 4)])
    painter.restore()


class Sign(QWidget):
    """The same sign as a widget, at the height of the first line of the text beside it."""

    def __init__(self, level: str, line: int = 18) -> None:
        super().__init__()
        self.level, self.line = level, line
        self.setFixedWidth(16)
        self.setMinimumHeight(line)

    def paintEvent(self, event) -> None:
        paint_sign(QPainter(self), 1, self.line / 2, self.level)


class KeyButton(QPushButton):
    """A button that shows its key, so that the second time the hand stays on the keyboard."""

    def __init__(self, text: str, key: str) -> None:
        super().__init__(text)
        self.key = key
        self.setProperty("role", "key")

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        paint_key(painter, QRectF(self.width() - 32, self.height() / 2 - 10, 20, 20), self.key, self.palette().buttonText().color())


def paint_key(painter: QPainter, area: QRectF, text: str, colour: QColor) -> None:
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    faint = QColor(colour)
    faint.setAlpha(110)
    painter.setPen(QPen(faint, 1))
    painter.drawRoundedRect(area, 4, 4)
    painter.setPen(colour)
    font = QFont(painter.font())
    font.setPixelSize(11)
    font.setBold(False)
    painter.setFont(font)
    painter.drawText(area, Qt.AlignmentFlag.AlignCenter, text)
    painter.restore()


class Keys(QWidget):
    """The keys that work here, drawn as keys: "K keep"."""

    def __init__(self, keys: list[tuple[str, str]]) -> None:
        super().__init__()
        self.keys = keys
        self.setFixedHeight(28)
        self.setAccessibleName(", ".join(f"{key}: {text}" for key, text in keys))
        self.setMinimumWidth(10)

    def paintEvent(self, event) -> None:
        painter, x = QPainter(self), 0.0
        measure = painter.fontMetrics()
        for key, text in self.keys:
            wide = max(20.0, measure.horizontalAdvance(key) + 8.0)
            room = measure.horizontalAdvance(text)
            if x + wide + room + 6 > self.width():
                return
            paint_key(painter, QRectF(x + 0.5, 4.5, wide, 19), key, QColor(theme.current().quiet))
            painter.setPen(QColor(theme.current().quiet))
            painter.drawText(QRectF(x + wide + 7, 0, room + 4, 28), Qt.AlignmentFlag.AlignVCenter, text)
            x += wide + room + 26
