"""The picture: brightness, zoom, outlines of segmentations, and a ruler."""

from __future__ import annotations

import numpy as np

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from scantidy.gui import theme
from scantidy.gui.pixels import picture
from scantidy.gui.views import View

HELP = "Wheel: next slice. Drag: brightness and contrast. Pinch or Ctrl and wheel: zoom. Double-click: back to normal."
SLIDE_HELP = "Wheel: zoom. Drag: move. Double-click: back to the whole slide."
LETTERS = QColor("#b9cad3")


class Picture(QWidget):
    turned = Signal(int)  # so many slices further
    looked_closer = Signal(QRectF, int)  # part of a slide (0 to 1) that is wanted sharp, and how wide on the screen

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.view: View | None = None
        self.image: QImage | None = None
        self.sharp: tuple[QRectF, QImage] | None = None  # part of a slide in full detail
        self.window_: tuple[float, float] | None = None  # centre, width; None = as stored in the file
        self.colours: dict[tuple[str, int], tuple[int, int, int]] = {}  # structures to draw
        self.message = self.corner = ""
        self.zoom, self.middle = 1.0, QPointF(0.5, 0.5)
        self.grabbed: QPointF | None = None
        self.wheel = 0.0
        self.pause = QTimer(self, singleShot=True, interval=60)
        self.pause.timeout.connect(self.ask_for_detail)

    # ---- what is shown

    @property
    def is_slide(self) -> bool:
        return self.view is not None and self.view.piece.whole != (0, 0)

    def show_view(self, view: View) -> None:
        self.view, self.message = view, ""
        self.setToolTip(SLIDE_HELP if self.is_slide else HELP)
        self.redraw()

    def show_image(self, image: QImage) -> None:
        self.view, self.image, self.message, self.sharp = None, image, "", None
        self.setToolTip("")
        self.update()

    def say(self, message: str) -> None:
        self.view = self.image = self.sharp = None
        self.message = message
        self.update()

    def reset(self) -> None:
        """Forget zoom and brightness of the picture before."""
        self.zoom, self.middle, self.window_, self.sharp = 1.0, QPointF(0.5, 0.5), None, None

    def set_window(self, window: tuple[float, float] | None) -> None:
        self.window_ = window
        self.redraw()

    def show_detail(self, part: QRectF, values: np.ndarray) -> None:
        rows, columns = values.shape[:2]
        data = np.ascontiguousarray(values)
        self.sharp = part, QImage(data.data, columns, rows, columns * 3, QImage.Format.Format_RGB888).copy()
        self.update()

    def redraw(self) -> None:
        if self.view:
            piece = self.view.piece
            self.image = picture(piece, *(self.window_ or (piece.centre, piece.width)))
        self.update()

    # ---- drawing

    def area(self) -> QRectF:
        """Where the whole image lies on the widget; larger than the widget when zoomed in."""
        assert self.image is not None
        wide, tall = float(self.image.width()), self.image.height() * (self.view.piece.aspect if self.view else 1.0)
        scale = min(self.width() / max(1, wide), self.height() / max(1, tall)) * self.zoom
        wide, tall = wide * scale, tall * scale
        return QRectF(self.width() / 2 - self.middle.x() * wide, self.height() / 2 - self.middle.y() * tall, wide, tall)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(theme.current().film))
        painter.setPen(LETTERS)
        if self.image is None or self.image.isNull():
            painter.drawText(self.rect().adjusted(20, 20, -20, -20), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)
            return
        area = self.area()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, area.width() < 6 * self.image.width())
        painter.drawImage(area, self.image)
        if self.sharp:
            part, image = self.sharp
            place = QRectF(area.x() + part.x() * area.width(), area.y() + part.y() * area.height(), part.width() * area.width(), 0)
            place.setHeight(part.height() * area.height())
            painter.drawImage(place, image)
        self.draw_outlines(painter, area)
        self.draw_letters(painter, area)

    def draw_outlines(self, painter: QPainter, area: QRectF) -> None:
        if not self.view or not self.view.outlines or not self.image:
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        across, down = area.width() / self.image.width(), area.height() / self.image.height()
        for key, curves in self.view.outlines.items():
            if key not in self.colours:
                continue
            path = QPainterPath()
            for curve in curves:
                points = [QPointF(area.x() + x * across, area.y() + y * down) for x, y in curve.tolist()]
                path.moveTo(points[0])
                for point in points[1:]:
                    path.lineTo(point)
                path.closeSubpath()
            colour = QColor(*self.colours[key])
            painter.setPen(QPen(colour, 1.6))
            colour.setAlpha(50)
            painter.setBrush(colour)
            painter.drawPath(path)
        painter.setBrush(Qt.BrushStyle.NoBrush)

    def draw_letters(self, painter: QPainter, area: QRectF) -> None:
        painter.setPen(LETTERS)
        if self.corner:
            self.draw_label(painter, self.corner, left=True)
        if not self.view:
            return
        piece = self.view.piece
        left, top = piece.sides
        if left:
            painter.drawText(self.rect().adjusted(8, 0, 0, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, left)
            painter.drawText(self.rect().adjusted(0, 6, 0, 0), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, top)
        if piece.mm:
            wide = piece.whole[0] or piece.values.shape[1]
            on_screen = area.width() / (wide * piece.mm)  # screen pixels per mm
            length = ruler_length(self.width() / 4 / on_screen)
            size = length * on_screen
            x, y = self.width() - 12.0, self.height() - 14.0
            painter.setPen(QPen(LETTERS, 2))
            painter.drawLine(QPointF(x - size, y), QPointF(x, y))
            painter.setPen(LETTERS)
            text = f"{length:g} mm" if length >= 1 else f"{length * 1000:g} µm"
            painter.drawText(QRectF(x - 120, y - 22, 120, 18), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text)

    def draw_label(self, painter: QPainter, text: str, left: bool) -> None:
        box = painter.fontMetrics().boundingRect(text).adjusted(-6, -4, 6, 4)
        box.moveBottomLeft(self.rect().bottomLeft() + QPointF(8, -8).toPoint())
        painter.fillRect(box, QColor(5, 9, 12, 190))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    # ---- zoom and move

    def zoom_at(self, factor: float, where: QPointF) -> None:
        """Zoom so that the point under the mouse stays where it is."""
        if self.image is None:
            return
        area = self.area()
        across, down = (where.x() - area.x()) / area.width(), (where.y() - area.y()) / area.height()
        most = max(8.0, 2.0 * self.view.piece.whole[0] / max(1, self.image.width())) if self.view else 8.0
        self.zoom = max(1.0, min(most, self.zoom * factor))
        area = self.area()
        self.middle = QPointF(
            across - (where.x() - self.width() / 2) / area.width(), down - (where.y() - self.height() / 2) / area.height()
        )
        self.keep_inside()

    def move_by(self, moved: QPointF) -> None:
        area = self.area()
        self.middle -= QPointF(moved.x() / area.width(), moved.y() / area.height())
        self.keep_inside()

    def keep_inside(self) -> None:
        area = self.area()
        for size, room, get, put in (
            (area.width(), self.width(), self.middle.x, self.middle.setX),
            (area.height(), self.height(), self.middle.y, self.middle.setY),
        ):
            half = min(0.5, room / 2 / max(1.0, size))
            put(max(half, min(1 - half, get())))
        self.pause.start()
        self.update()

    def visible_part(self) -> QRectF:
        area = self.area()
        shown = area.intersected(QRectF(self.rect()))
        return QRectF(
            (shown.x() - area.x()) / area.width(), (shown.y() - area.y()) / area.height(),
            shown.width() / area.width(), shown.height() / area.height(),
        )  # fmt: skip

    def ask_for_detail(self) -> None:
        if self.is_slide and self.image and self.area().width() * self.devicePixelRatioF() > 1.05 * self.image.width():
            part = self.visible_part()
            self.looked_closer.emit(part, round(part.width() * self.area().width() * self.devicePixelRatioF()))

    # ---- mouse and trackpad

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.NativeGesture and event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:  # type: ignore[attr-defined]
            self.zoom_at(1 + event.value(), event.position())  # type: ignore[attr-defined]
            return True
        return super().event(event)

    def wheelEvent(self, event) -> None:
        turn = event.angleDelta().y() or event.angleDelta().x()
        if self.is_slide or event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom_at(1.0015**turn, event.position())
            return
        self.wheel += turn
        steps = int(self.wheel / 120)  # trackpads send small steps
        self.wheel -= 120 * steps
        if steps:
            self.turned.emit(steps)

    def mousePressEvent(self, event) -> None:
        self.grabbed = event.position()

    def mouseMoveEvent(self, event) -> None:
        if self.grabbed is None or self.image is None:
            return
        moved, self.grabbed = event.position() - self.grabbed, event.position()
        piece = self.view.piece if self.view else None
        if piece is None or piece.colour or event.modifiers() & Qt.KeyboardModifier.ShiftModifier or self.zoom > 1:
            self.move_by(moved)
            return
        centre, width = self.window_ or (piece.centre, piece.width)
        pace = piece.width / 250
        self.window_ = centre - moved.y() * pace, max(pace, width + moved.x() * pace)
        self.redraw()

    def mouseReleaseEvent(self, event) -> None:
        self.grabbed = None

    def mouseDoubleClickEvent(self, event) -> None:
        self.reset()
        self.redraw()

    def resizeEvent(self, event) -> None:
        self.pause.start()


def ruler_length(most: float) -> float:
    """The longest round length that fits: 1, 2 or 5 times a power of ten."""
    power = 10.0 ** np.floor(np.log10(max(most, 1e-6)))
    return float(max(power * n for n in (1, 2, 5) if power * n <= most * 1.0001))
