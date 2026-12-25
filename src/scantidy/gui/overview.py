"""One small picture per patient, side by side. The eye finds the odd one faster than any rule."""

from __future__ import annotations

from PySide6.QtCore import QAbstractListModel, QModelIndex, QPointF, QRect, QSize, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QAbstractItemView, QHBoxLayout, QListView, QStyle, QStyledItemDelegate, QVBoxLayout, QWidget

from scantidy.gui import theme
from scantidy.gui.basics import DropDown, label, paint_sign
from scantidy.gui.lists import level_of, remark_of
from scantidy.gui.pixels import Loader, picture
from scantidy.gui.views import load_view, names_of, slice_with_most
from scantidy.model import Library, Series
from scantidy.people import holdings
from scantidy.read.pixels import frames_of

SIDE = 300  # pixels of a small picture; drawn at about half of it, so that it stays sharp on fine screens
Key = tuple[str, int, tuple[str, ...]]
Colours = tuple[tuple[tuple[str, int], tuple[int, int, int]], ...]


def can_be_shown(series: Series) -> bool:
    shown = series.scan or series
    return bool(shown.get("Rows")) and (not series.is_mask or series.scan is not None)


def small_picture(path: str, frame: int, masks: tuple[str, ...], colours: Colours) -> QImage:
    """Runs in the background."""
    view = load_view(path, frame, masks)
    piece = view.piece
    image = picture(piece, piece.centre, piece.width)
    wide, tall = image.width(), image.height() * piece.aspect
    scale = SIDE / max(wide, tall)
    size = QSize(max(1, round(wide * scale)), max(1, round(tall * scale)))
    image = image.scaled(size, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
    if not view.outlines:
        return image
    image = image.convertToFormat(QImage.Format.Format_RGB32)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    across, down = size.width() / piece.values.shape[1], size.height() / piece.values.shape[0]
    known = dict(colours)
    for key, curves in view.outlines.items():
        path_ = QPainterPath()
        for curve in curves:
            points = [QPointF(x * across, y * down) for x, y in curve.tolist()]
            path_.moveTo(points[0])
            for point in points[1:]:
                path_.lineTo(point)
            path_.closeSubpath()
        painter.setPen(QPen(QColor(*known.get(key, (230, 85, 60))), 2.4))
        painter.drawPath(path_)
    painter.end()
    return image


class OverviewModel(QAbstractListModel):
    def __init__(self) -> None:
        super().__init__()
        self.library = Library("")
        self.kind = ""
        self.rows: list[Series] = []
        self.given: list[Series] = []
        self.where: dict[Key, list[int]] = {}
        self.pictures = Loader(keep=800, threads=3)
        self.pixmaps: dict[Key, QPixmap | None] = {}
        self.pictures.ready.connect(self.arrived)
        self.asked = 0

    def show_library(self, library: Library) -> None:
        self.library = library
        self.pictures.drop_waiting()
        self.pixmaps.clear()

    def show(self, series: list[Series]) -> None:
        """One picture for every image of this kind, of the patients in the list. Scans without a patient stand for themselves."""
        self.beginResetModel()
        self.pictures.drop_waiting()
        self.given = series
        has, person = holdings(self.library), self.library.person
        people = {person(s) for s in series} - {""}
        alone = {id(s) for s in series if not person(s)}
        self.rows = [
            s
            for s in self.library.series
            if has.column.get(id(s)) == self.kind and can_be_shown(s) and (person(s) in people or id(s) in alone)
        ]
        self.rows.sort(key=lambda s: (not person(s), person(s).casefold()))
        self.where = {}
        for n, s in enumerate(self.rows):
            self.where.setdefault(key_of(s), []).append(n)
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        series = self.rows[index.row()]
        name = self.library.person(series) or "No ID"
        if role == Qt.ItemDataRole.DisplayRole:
            return name
        if role in (Qt.ItemDataRole.ToolTipRole, Qt.ItemDataRole.AccessibleDescriptionRole):
            return "\n".join(filter(None, [name, remark_of(self.library, [series], whole=True)]))
        return None

    def small(self, series: Series) -> QPixmap | None:
        key = key_of(series)
        if key in self.pixmaps:
            return self.pixmaps[key]
        colours = tuple((k, c) for k, _, c, _ in names_of([series])) if series.is_mask else ()
        self.asked += 1  # what was asked for last is on the screen now
        self.pictures.get(key, small_picture, *key, colours, priority=self.asked)
        return None

    def arrived(self, key: Key, result) -> None:
        if len(self.pixmaps) > 3000:
            self.pixmaps.clear()
        self.pixmaps[key] = None if isinstance(result, Exception) else QPixmap.fromImage(result)
        for row in self.where.get(key, []):
            self.dataChanged.emit(self.index(row), self.index(row))


def key_of(series: Series) -> Key:
    """The middle of the scan, or for a segmentation the middle of what is marked."""
    shown = series.scan or series
    frames = frames_of(shown.images)
    if series.is_mask:
        return *frames[slice_with_most(series, shown, len(frames))], (series.first.path,)
    return *frames[len(frames) // 2], ()


class SmallPicture(QStyledItemDelegate):
    LEAST = 146

    def __init__(self, parent) -> None:
        super().__init__(parent)
        self.side = self.LEAST

    def sizeHint(self, option, index) -> QSize:
        return QSize(self.side, self.side + 36)

    def paint(self, painter: QPainter, option, index) -> None:
        model, t = index.model(), theme.current()
        series: Series = model.rows[index.row()]
        made = model.library.decisions.of(model.library, series) if model.library.decisions else None
        painter.save()
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect.adjusted(1, 1, -1, -1), QColor(t.accent))
            painter.fillRect(option.rect.adjusted(4, 4, -4, -4), QColor(t.selected))
        box = option.rect.adjusted(8, 8, -8, -6)
        film = QRect(box.x(), box.y(), box.width(), box.width())
        painter.fillRect(film, QColor(t.film))
        if small := model.small(series):
            size = small.size().scaled(film.size(), Qt.AspectRatioMode.KeepAspectRatio)
            place = QRect(
                film.x() + (film.width() - size.width()) // 2, film.y() + (film.height() - size.height()) // 2, size.width(), size.height()
            )
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.setOpacity(0.3 if made and made.skip else 1)
            painter.drawPixmap(place, small)
            painter.setOpacity(1)
        elif key_of(series) in model.pixmaps:
            painter.setPen(QColor(150, 160, 170))
            painter.drawText(film, Qt.AlignmentFlag.AlignCenter, "Cannot be shown")
        line = QRect(box.x(), film.bottom() + 5, box.width(), 17)
        painter.setPen(QColor(t.quiet if made and made.skip else t.ink))
        painter.drawText(
            line, Qt.AlignmentFlag.AlignVCenter, painter.fontMetrics().elidedText(index.data(), Qt.TextElideMode.ElideMiddle, line.width())
        )
        if remark := remark_of(model.library, [series]):
            painter.setPen(QColor(t.quiet))
            low = line.translated(0, 17)
            if level := level_of(model.library, [series]):
                paint_sign(painter, low.x(), low.center().y() + 0.5, level)
                low.adjust(16, 0, 0, 0)
            text = painter.fontMetrics().elidedText(remark, Qt.TextElideMode.ElideRight, low.width())
            painter.drawText(low, Qt.AlignmentFlag.AlignVCenter, text)
        painter.restore()


class Grid(QListView):
    def __init__(self) -> None:
        super().__init__()
        self.rows = OverviewModel()
        self.setModel(self.rows)
        self.cells = SmallPicture(self)
        self.setItemDelegate(self.cells)
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)
        self.setUniformItemSizes(True)
        self.setLayoutMode(QListView.LayoutMode.Batched)
        self.setBatchSize(500)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)  # so that the width does not depend on it
        self.setAccessibleName("Pictures")

    def resizeEvent(self, event) -> None:
        """As many as fit, and as large as possible: no empty strip at the side."""
        room = self.viewport().width() - 4
        self.cells.side = max(SmallPicture.LEAST, room // max(1, room // SmallPicture.LEAST))
        self.setGridSize(QSize(self.cells.side, self.cells.side + 36))
        super().resizeEvent(event)

    def chosen(self) -> list[Series]:
        """Everything of the selected patients, as far as the list shows it."""
        person = self.rows.library.person
        rows = [self.rows.rows[i.row()] for i in self.selectionModel().selectedIndexes()]
        people, alone = {person(s) for s in rows} - {""}, {id(s) for s in rows}
        return [s for s in self.rows.given if person(s) in people or id(s) in alone]


class Overview(QWidget):
    """The small pictures, and above them which kind of image they show."""

    def __init__(self) -> None:
        super().__init__()
        self.grid = Grid()
        self.kinds = DropDown()
        self.kinds.setAccessibleName("Kind of image")
        self.kinds.currentTextChanged.connect(self.show_kind)
        above = QHBoxLayout()
        above.setSpacing(10)
        above.addWidget(label("Show", wrap=False))
        above.addWidget(self.kinds)
        above.addWidget(label("in the middle of every scan", "quiet", wrap=False))
        above.addStretch()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addLayout(above)
        layout.addWidget(self.grid, 1)

    def show_library(self, library: Library) -> None:
        self.grid.rows.show_library(library)
        has = holdings(library)
        there = {has.column[id(s)] for s in library.series if can_be_shown(s)}
        self.kinds.blockSignals(True)
        self.kinds.clear()
        self.kinds.addItems([c for c in has.columns if c in there] + sorted(there - {*has.columns}))
        self.kinds.blockSignals(False)
        self.grid.rows.kind = self.kinds.currentText()

    def show_kind(self, kind: str) -> None:
        self.grid.rows.kind = kind
        self.grid.rows.show(self.grid.rows.given)
        if self.grid.rows.rows:
            self.grid.setCurrentIndex(self.grid.rows.index(0))
