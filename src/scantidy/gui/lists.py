"""The two lists: scans as a table, photos as thumbnails."""

from __future__ import annotations

import os

from dataclasses import dataclass

from PySide6.QtCore import QAbstractListModel, QAbstractTableModel, QModelIndex, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPixmap
from PySide6.QtWidgets import QAbstractItemView, QApplication, QHeaderView, QListView, QStyle, QStyledItemDelegate, QTableView

from scantidy.check.library import brief
from scantidy.fields import Fact
from scantidy.gui import theme
from scantidy.gui.basics import paint_sign
from scantidy.gui.pixels import Loader, load_photo
from scantidy.gui.strip import paint_strip
from scantidy.model import NOTE, PROBLEM, Finding, Library, Photo, Series
from scantidy.people import holdings, main_columns
from scantidy.read.tables import main_facts

COLUMNS = ["Patient", "Date", "Kind", "Series", "Slices", "What to look at"]
WIDTHS = (98, 104, 102, 112, 90)
PATIENT, DATE = 0, 1
LEVEL = Qt.ItemDataRole.UserRole + 1  # how serious the remark of a row is
ROOM, OTHER = 330, "More"  # width of all columns with ticks
WIDEST = 190  # for long patient IDs; still longer ones are shortened in the middle, because they differ at the end
SLICES, REMARKS = 4, 5


def remark_of(library: Library, series: list[Series], whole: bool = False) -> str:
    """What was decided, or else what there is to look at."""
    made = library.decisions.of(library, series[0]) if library.decisions else None
    if made:
        return ("Skipped" if made.skip else "Kept") + (f": {made.because}" if made.because else "")
    found = [f for s in series for f in s.findings]
    return "\n".join(dict.fromkeys(f.text for f in found)) if whole else remarks(found)


def has_problem(series: list[Series]) -> bool:
    return any(f.level == PROBLEM for s in series for f in s.findings)


def level_of(library: Library, series: list[Series]) -> str:
    """The sign beside a row. None any more as soon as somebody has decided."""
    if library.decisions and library.decisions.of(library, series[0]):
        return ""
    return PROBLEM if has_problem(series) else NOTE if any(s.findings for s in series) else ""


def is_skipped(library: Library, series: Series) -> bool:
    return bool(library.decisions) and library.decisions.skips(library, series)


class SeriesModel(QAbstractTableModel):
    def __init__(self) -> None:
        super().__init__()
        self.library = Library("")
        self.code = ""  # if only one kind of finding is shown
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
            return remark_of(self.library, [series], whole=True) if column == REMARKS else self.text(series, column)
        if role == Qt.ItemDataRole.ForegroundRole and is_skipped(self.library, series):
            return QColor(theme.current().quiet)
        if role == LEVEL:
            return level_of(self.library, [series])
        return None

    def text(self, series: Series, column: int) -> str:
        if column == REMARKS:
            return said_about([series], self.code) if self.code else remark_of(self.library, [series])
        slices = f"{series.frames:,}" if series.get("Rows") and series.modality != "Slide" else ""
        return (series.patient or "No ID", series.date, series.kind, series.name, slices)[column]

    def sort(self, column: int, order=Qt.SortOrder.AscendingOrder) -> None:
        def key(series: Series):
            if column == SLICES:
                return series.frames
            if column == REMARKS:  # most serious first, and what was decided at the end
                decided = bool(self.library.decisions) and self.library.decisions.of(self.library, series) is not None
                return decided, *(-sum(f.level == level for f in series.findings) for level in (PROBLEM, "note"))
            return self.text(series, column).casefold()

        self.layoutAboutToBeChanged.emit()
        self.rows.sort(key=key, reverse=order == Qt.SortOrder.DescendingOrder)
        self.layoutChanged.emit()


class RemarkDelegate(QStyledItemDelegate):
    """The remark with its sign: a triangle for a problem, a dot for something to know."""

    def paint(self, painter: QPainter, option, index) -> None:
        self.initStyleOption(option, index)
        text, level = option.text, index.data(LEVEL)
        option.text = ""
        option.widget.style().drawControl(QStyle.ControlElement.CE_ItemViewItem, option, painter, option.widget)
        if not text:
            return
        area = option.rect.adjusted(9, 0, -6, 0)
        if level:
            paint_sign(painter, area.x(), area.center().y() + 0.5, level)
            area.adjust(18, 0, 0, 0)
        painter.save()
        painter.setPen(QColor(theme.current().ink if level else theme.current().quiet))
        text = painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, area.width())
        painter.drawText(area, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
        painter.restore()


class StripDelegate(QStyledItemDelegate):
    """Draws the slice strip with the number of slices next to it."""

    def paint(self, painter: QPainter, option, index) -> None:
        self.initStyleOption(option, index)
        series, text = index.model().rows[index.row()], option.text
        option.text = ""
        option.widget.style().drawControl(QStyle.ControlElement.CE_ItemViewItem, option, painter, option.widget)
        area = option.rect.adjusted(8, 0, -8, 0)
        room = 36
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
        self.was_narrow = False
        self.setModel(self.rows)
        self.setItemDelegateForColumn(SLICES, StripDelegate(self))
        self.setItemDelegateForColumn(REMARKS, RemarkDelegate(self))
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

    def focus_on(self, code: str) -> None:
        """With one kind of finding, there is room for the whole sentence."""
        if code != self.rows.code:
            self.rows.code = code
            self.make_room(self.rows.library)

    def make_room(self, library: Library) -> None:
        """Columns for what is in the folder: wide enough for the patient IDs, and dates only if there are any."""
        self.rows.library, series = library, library.series
        longest = max((self.fontMetrics().horizontalAdvance(p) for p in {s.patient for s in series}), default=0)
        self.setColumnWidth(PATIENT, max(WIDTHS[PATIENT], min(longest + 26, WIDEST - 40)))
        self.was_narrow = self.width() < 620
        less = bool(self.rows.code) or self.was_narrow  # what there is to look at has the first right to the room
        self.setColumnHidden(DATE, less or not any(s.date for s in series))
        self.setColumnHidden(SLICES, less)
        self.setColumnHidden(REMARKS, not library.decisions and not any(s.findings for s in series))
        last = SLICES if self.isColumnHidden(REMARKS) else REMARKS
        for column in (SLICES, REMARKS):
            mode = QHeaderView.ResizeMode.Stretch if column == last else QHeaderView.ResizeMode.Interactive
            self.horizontalHeader().setSectionResizeMode(column, mode)
        if last == REMARKS:
            self.setColumnWidth(SLICES, WIDTHS[SLICES])

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if (self.width() < 620) != self.was_narrow:
            self.make_room(self.rows.library)

    def chosen(self) -> list[Series]:
        return [self.rows.rows[i.row()] for i in self.selectionModel().selectedRows()]


@dataclass
class Person:
    """One row: a patient, or all scans that do not say whose they are."""

    name: str
    series: list[Series]  # those the filters leave
    has: dict[str, list[Series]]
    facts: list[str]

    def series_in(self, column: str) -> Series:
        """What to show for a click into this column."""
        return next(iter(self.has.get(column, [])), None) or next((s for s in self.series if s.masks), self.series[0])


class PeopleModel(QAbstractTableModel):
    """Patients from top to bottom, kinds of images from left to right. A gap is a missing image."""

    def __init__(self) -> None:
        super().__init__()
        self.library = Library("")
        self.code = ""  # if only one kind of finding is shown
        self.kinds: list[str] = []
        self.rest: list[str] = []  # kinds without a column of their own
        self.facts: list[Fact] = []
        self.rows: list[Person] = []

    def show_library(self, library: Library) -> None:
        self.beginResetModel()
        self.library, self.rows = library, []
        self.facts = main_facts(library, most=2)
        everything = holdings(library).columns
        most = next((n for n in range(len(everything), 3, -1) if sum(map(self.width, main_columns(library, n))) <= ROOM), 3)
        self.kinds = main_columns(library, most)
        self.rest = sorted({*holdings(library).column.values()} - {*self.kinds})
        self.kinds += [OTHER] if self.rest else []
        self.endResetModel()

    def show(self, series: list[Series]) -> None:
        self.beginResetModel()
        has = holdings(self.library)
        people: dict[str, list[Series]] = {}
        for s in series:
            people.setdefault(self.library.person(s), []).append(s)
        self.rows = []
        for name, own in people.items():
            known = [", ".join(f.about(name)) for f in self.facts]
            kinds = dict(has.of.get(name.casefold(), {}))
            if not name:  # scans without a patient have only what the list shows
                for s in own:
                    kinds.setdefault(has.column[id(s)], []).append(s)
            if rest := [s for kind in self.rest for s in kinds.get(kind, [])]:
                kinds[OTHER] = rest
            self.rows.append(Person(name, own, kinds, known))
        self.rows.sort(key=lambda p: (not p.name, p.name.casefold()))
        self.endResetModel()

    @staticmethod
    def width(text: str) -> int:
        return QFontMetrics(QApplication.font()).horizontalAdvance(text) + 26

    @property
    def heads(self) -> list[str]:
        return ["Patient", *self.kinds, *(f.title for f in self.facts), "What to look at"]

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return len(self.heads)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            return self.heads[section]
        return None

    def is_kind(self, column: int) -> bool:
        return 1 <= column <= len(self.kinds)

    def text(self, person: Person, column: int) -> str:
        if column == 0:
            return person.name or "No ID"
        if self.is_kind(column):
            count = len(person.has.get(self.kinds[column - 1], []))
            return "–" if not count else "✓" if count == 1 else f"{count}"
        if column < len(self.heads) - 1:
            return person.facts[column - 1 - len(self.kinds)] or "–"
        return said_about(person.series, self.code) if self.code else remark_of(self.library, person.series)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        person, column = self.rows[index.row()], index.column()
        text = self.text(person, column)
        if role == Qt.ItemDataRole.DisplayRole:
            return text
        if role == Qt.ItemDataRole.ToolTipRole:
            if self.is_kind(column):
                if self.kinds[column - 1] == OTHER:
                    return ", ".join(k for k in self.rest if k in person.has) or "Nothing else"
                return f"No {self.kinds[column - 1]}" if text == "–" else f"Show the {self.kinds[column - 1]}"
            return remark_of(self.library, person.series, whole=True) if column == len(self.heads) - 1 else text
        if role == Qt.ItemDataRole.TextAlignmentRole and self.is_kind(column):
            return Qt.AlignmentFlag.AlignCenter
        if role == Qt.ItemDataRole.ForegroundRole:
            return QColor(theme.current().quiet) if text == "–" or is_skipped(self.library, person.series[0]) else None
        if role == LEVEL and column == len(self.heads) - 1:
            return level_of(self.library, person.series)
        return None

    def sort(self, column: int, order=Qt.SortOrder.AscendingOrder) -> None:
        self.layoutAboutToBeChanged.emit()
        if 0 <= column < len(self.heads):
            self.rows.sort(
                key=lambda p: ("" if self.text(p, column) == "–" else self.text(p, column)).casefold(),
                reverse=order == Qt.SortOrder.DescendingOrder,
            )
        self.layoutChanged.emit()


class PeopleTable(QTableView):
    """A click on a tick shows that image."""

    def __init__(self) -> None:
        super().__init__()
        self.rows = PeopleModel()
        self.remarks, self.plain = RemarkDelegate(self), QStyledItemDelegate(self)
        self.setModel(self.rows)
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
        header.setStretchLastSection(True)
        self.setAccessibleName("Patients")

    def focus_on(self, code: str) -> None:
        """With one kind of finding, the ticks make room for the whole sentence."""
        self.rows.code = code
        self.make_room()

    def make_room(self) -> None:
        for column in range(1, len(self.rows.heads) - 1):
            self.setColumnHidden(column, bool(self.rows.code))
        self.show_remarks()

    def show_library(self, library: Library) -> None:
        self.setItemDelegateForColumn(len(self.rows.heads) - 1, self.plain)
        for column in range(1, len(self.rows.heads)):
            self.setColumnHidden(column, False)
        self.rows.show_library(library)
        self.setItemDelegateForColumn(len(self.rows.heads) - 1, self.remarks)
        measure = self.fontMetrics()
        longest = max((measure.horizontalAdvance(library.person(s)) for s in library.series), default=0)
        self.setColumnWidth(PATIENT, max(WIDTHS[PATIENT], min(longest + 26, WIDEST)))
        for column, head in enumerate(self.rows.heads[1:-1], 1):
            said = self.rows.facts[column - 1 - len(self.rows.kinds)].groups() if not self.rows.is_kind(column) else []
            room = max(measure.horizontalAdvance(t) for t in [head, *said[:12]])
            self.setColumnWidth(column, min(room + 26, WIDEST))
        self.show_remarks()

    def chosen(self) -> list[Series]:
        return [s for i in self.selectionModel().selectedRows() for s in self.rows.rows[i.row()].series]

    def show_remarks(self) -> None:
        library = self.rows.library
        nothing = not self.rows.code and not library.decisions and not any(s.findings for s in library.series)
        self.setColumnHidden(len(self.rows.heads) - 1, nothing)

    def shown_series(self) -> Series | None:
        index = self.currentIndex()
        if not index.isValid() or index.row() >= len(self.rows.rows):
            return None
        column = index.column()
        return self.rows.rows[index.row()].series_in(self.rows.kinds[column - 1] if self.rows.is_kind(column) else "")


def remarks(findings: list[Finding]) -> str:
    """The first one, and how many more."""
    findings = sorted({f.code: f for f in findings}.values(), key=lambda f: f.level != PROBLEM)
    return (brief(findings[0]) + (f"  +{len(findings) - 1}" if len(findings) > 1 else "")) if findings else ""


def said_about(series: list[Series], code: str) -> str:
    """What exactly was found, when the list shows only one kind of finding."""
    return " ".join(dict.fromkeys(f.text for s in series for f in s.findings if f.code == code))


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
    LEAST = 172

    def __init__(self, parent) -> None:
        super().__init__(parent)
        self.side = self.LEAST

    def sizeHint(self, option, index) -> QSize:
        return QSize(self.side, self.side + 4)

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
        self.cells = PhotoDelegate(self)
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
        self.setAccessibleName("Photos")

    def resizeEvent(self, event) -> None:
        room = self.viewport().width() - 4
        self.cells.side = max(PhotoDelegate.LEAST, room // max(1, room // PhotoDelegate.LEAST))
        self.setGridSize(QSize(self.cells.side, self.cells.side + 4))
        super().resizeEvent(event)

    def chosen(self) -> list[Photo]:
        return [self.rows.rows[i.row()] for i in self.selectionModel().selectedIndexes()]
