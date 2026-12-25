"""The two lists: scans as a table, photos as thumbnails."""

from __future__ import annotations

import os

from PySide6.QtCore import QAbstractListModel, QAbstractTableModel, QModelIndex, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QListView, QStyle, QStyledItemDelegate, QTableView

from scantidy.check.library import brief
from scantidy.gui import theme
from scantidy.gui.pixels import Loader, load_photo
from scantidy.gui.strip import paint_strip
from scantidy.model import PROBLEM, Photo, Series

COLUMNS = ["Patient", "Date", "Kind", "Series", "Slices", "What to look at"]
WIDTHS = (98, 96, 108, 132, 116)
PATIENT, DATE = 0, 1
WIDEST = 190  # for long patient IDs; still longer ones are shortened in the middle, because they differ at the end
SLICES, REMARKS = 4, 5


class SeriesModel(QAbstractTableModel):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[Series] = []

    def show(self, rows: list[Series]) -> None:
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return len(COLUMNS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return COLUMNS[section]
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        series, column = self.rows[index.row()], index.column()
        if role == Qt.ItemDataRole.DisplayRole:
            return self.text(series, column)
        if role == Qt.ItemDataRole.ToolTipRole:
            return "\n".join(f.text for f in series.findings) if column == REMARKS else self.text(series, column)
        if role == Qt.ItemDataRole.ForegroundRole and column == REMARKS and series.findings:
            t = theme.current()
            return QColor(t.problem if series.findings[0].level == PROBLEM else t.note)
        return None

    @staticmethod
    def text(series: Series, column: int) -> str:
        if column == REMARKS:
            more = len(series.findings) - 1
            return (brief(series.findings[0]) + (f", and {more} more" if more > 0 else "")) if series.findings else ""
        slices = f"{series.frames:,}" if series.get("Rows") and series.modality != "Slide" else ""
        return (series.patient or "No ID", series.date, series.kind, series.name, slices)[column]

    def sort(self, column: int, order=Qt.SortOrder.AscendingOrder) -> None:
        def key(series: Series):
            if column == SLICES:
                return series.frames
            if column == REMARKS:  # most serious first
                return tuple(-sum(f.level == level for f in series.findings) for level in (PROBLEM, "note"))
            return self.text(series, column).casefold()

        self.layoutAboutToBeChanged.emit()
        self.rows.sort(key=key, reverse=order == Qt.SortOrder.DescendingOrder)
        self.layoutChanged.emit()


class StripDelegate(QStyledItemDelegate):
    """Draws the slice strip with the number of slices next to it."""

    def paint(self, painter: QPainter, option, index) -> None:
        self.initStyleOption(option, index)
        series, text = index.model().rows[index.row()], option.text
        option.text = ""
        option.widget.style().drawControl(QStyle.ControlElement.CE_ItemViewItem, option, painter, option.widget)
        area = option.rect.adjusted(8, 0, -8, 0)
        room = 44
        painter.save()
        if len(series.offsets) > 1:
            paint_strip(painter, QRectF(area.x(), area.center().y() - 5, area.width() - room - 10, 12), series)
        painter.setPen(QColor(theme.current().problem if series.gaps else theme.current().ink))
        painter.drawText(QRect(area.right() - room, area.y(), room, area.height()), Qt.AlignmentFlag.AlignVCenter, text)
        painter.restore()


class IdDelegate(QStyledItemDelegate):
    def initStyleOption(self, option, index) -> None:
        super().initStyleOption(option, index)
        option.textElideMode = Qt.TextElideMode.ElideMiddle


class SeriesTable(QTableView):
    def __init__(self) -> None:
        super().__init__()
        self.rows = SeriesModel()
        self.setModel(self.rows)
        self.setItemDelegateForColumn(SLICES, StripDelegate(self))
        self.setItemDelegateForColumn(PATIENT, IdDelegate(self))
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setShowGrid(False)
        self.setWordWrap(False)
        self.setSortingEnabled(True)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(34)
        header = self.horizontalHeader()
        header.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        header.setHighlightSections(False)
        for column, width in enumerate(WIDTHS):
            self.setColumnWidth(column, width)
        header.setSectionResizeMode(REMARKS, QHeaderView.ResizeMode.Stretch)
        self.setAccessibleName("Scans")

    def make_room(self, series: list[Series]) -> None:
        """Columns for what is in the folder: wide enough for the patient IDs, and dates only if there are any."""
        longest = max((self.fontMetrics().horizontalAdvance(p) for p in {s.patient for s in series}), default=0)
        self.setColumnWidth(PATIENT, max(WIDTHS[PATIENT], min(longest + 26, WIDEST)))
        self.setColumnHidden(DATE, not any(s.date for s in series))

    def chosen(self) -> list[Series]:
        return [self.rows.rows[i.row()] for i in self.selectionModel().selectedRows()]


class PhotoModel(QAbstractListModel):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[Photo] = []
        self.where: dict[str, int] = {}
        self.thumbnails = Loader(keep=600, threads=3)
        self.pixmaps: dict[str, QPixmap | None] = {}
        self.thumbnails.ready.connect(self.arrived)

    def show(self, rows: list[Photo]) -> None:
        self.beginResetModel()
        self.thumbnails.drop_waiting()
        self.rows = rows
        self.where = {p.path: i for i, p in enumerate(rows)}
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        photo = self.rows[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return os.path.basename(photo.path)
        if role == Qt.ItemDataRole.ToolTipRole:
            return "\n".join([os.path.basename(photo.path), *(f.text for f in photo.findings)])
        return None

    def thumbnail(self, photo: Photo) -> QPixmap | None:
        if photo.path in self.pixmaps:
            return self.pixmaps[photo.path]
        self.thumbnails.get(photo.path, load_photo, photo.path, QSize(320, 320))
        return None

    def arrived(self, path: str, result) -> None:
        if len(self.pixmaps) > 1500:
            self.pixmaps.clear()
        self.pixmaps[path] = None if isinstance(result, Exception) else QPixmap.fromImage(result)
        if (row := self.where.get(path)) is not None:
            self.dataChanged.emit(self.index(row), self.index(row))


class PhotoDelegate(QStyledItemDelegate):
    SIZE = QSize(172, 176)

    def sizeHint(self, option, index) -> QSize:
        return self.SIZE

    def paint(self, painter: QPainter, option, index) -> None:
        model, t = index.model(), theme.current()
        photo = model.rows[index.row()]
        painter.save()
        box = option.rect.adjusted(5, 5, -5, -5)
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect.adjusted(1, 1, -1, -1), QColor(t.selected))
        frame = QRect(box.x(), box.y(), box.width(), box.height() - 42)
        picture = model.thumbnail(photo)
        if picture:
            size = picture.size().scaled(frame.size(), Qt.AspectRatioMode.KeepAspectRatio)
            place = QRect(frame.x() + (frame.width() - size.width()) // 2, frame.bottom() + 1 - size.height(), size.width(), size.height())
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(place, picture)
        else:
            painter.fillRect(frame, QColor(t.ground))
        line = QRect(box.x(), frame.bottom() + 5, box.width(), 18)
        painter.setPen(QColor(t.ink))
        name = painter.fontMetrics().elidedText(index.data(), Qt.TextElideMode.ElideMiddle, line.width())
        painter.drawText(line, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, name)
        remark = next((f for f in photo.findings if f.code != "location"), None)
        if remark:
            painter.setPen(QColor(t.problem if remark.level == PROBLEM else t.note))
            text = brief(remark)
        else:
            painter.setPen(QColor(t.quiet))
            text = photo.taken[:10] or "No camera date"
        text = painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, line.width())
        painter.drawText(line.translated(0, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
        painter.restore()


class PhotoList(QListView):
    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.rows = PhotoModel()
        self.setModel(self.rows)
        self.setItemDelegate(PhotoDelegate(self))
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)
        self.setUniformItemSizes(True)
        self.setLayoutMode(QListView.LayoutMode.Batched)
        self.setBatchSize(500)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setAccessibleName("Photos")

    def chosen(self) -> list[Photo]:
        return [self.rows.rows[i.row()] for i in self.selectionModel().selectedIndexes()]
