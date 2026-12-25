"""Small parts that every page of the window uses."""

from __future__ import annotations

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import QComboBox, QLabel, QLayout, QMenu, QPushButton, QWidget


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
