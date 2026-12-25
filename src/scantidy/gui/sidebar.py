"""The left-hand list: everything, what is to be checked, what was decided, and the kinds of images. One click filters."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from typing import Any

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QStyle, QStyledItemDelegate

from scantidy.check.advice import ORDER
from scantidy.check.library import brief
from scantidy.gui import theme
from scantidy.gui.basics import paint_sign
from scantidy.model import PROBLEM, Library, Photo, Series
from scantidy.people import holdings, is_dataset

SCANS, PHOTOS, UNREADABLE, OVERVIEW, MORE = "scans", "photos", "unreadable", "overview", "more"
KINDS = 6  # shown at once; the rest is one click away
FEW = 3  # with so few items, the list itself is the overview


@dataclass(frozen=True)
class Filter:
    text: str
    count: int = 0
    of: str = SCANS
    keeps: Callable[[Any], bool] = lambda item: True
    level: str = ""  # which sign stands before it
    heading: bool = False
    code: str = ""  # the kind of finding, to say what it means
    aside: str = ""  # said on the right of a heading


def count_subjects(library: Library, items: Iterable[Series | Photo]) -> int:
    """How many patients. Scans without a patient are counted only among themselves, or 12 lost files would look like 12 people."""
    items = list(items)
    return len({library.person(i).casefold() for i in items} - {""}) or len(items)


def counted(library: Library, items: list) -> int:
    """Patients in a dataset, otherwise scans or photos: the same number as there are rows in the table."""
    return count_subjects(library, items) if items and isinstance(items[0], Series) and is_dataset(library) else len(items)


def filters_for(library: Library, every_kind: bool = False) -> list[Filter]:
    """What there is; what to look at, the most harmful first; what was decided; the kinds of images."""
    entries = []
    if len(library.items) > FEW:
        entries.append(Filter("Overview", of=OVERVIEW))
    if library.series:
        entries.append(Filter("All patients" if is_dataset(library) else "All scans", counted(library, library.series)))
    if library.photos:
        entries.append(Filter("All photos", len(library.photos), PHOTOS))
    entries += to_look_at(library)
    if library.decisions:
        entries += decided(library)
    return entries + kinds_of_images(library, every_kind) + years(library)


def to_look_at(library: Library) -> list[Filter]:
    def undecided(item) -> bool:
        return not library.decisions or library.decisions.of(library, item) is None

    found: dict[tuple[str, str], list] = defaultdict(list)
    names, levels = {}, defaultdict(set)
    noted = [i for i in library.items if i.findings]
    done = [i for i in noted if not undecided(i)]
    for of, items in ((SCANS, library.series), (PHOTOS, library.photos)):
        for item in items:
            if not item.findings or not undecided(item):
                continue  # nothing to see, or somebody has looked at it
            for finding in {f.code: f for f in reversed(item.findings)}.values():
                found[of, finding.code].append(item)
                names[of, finding.code] = brief(finding)
                levels[of, finding.code].add(finding.level)
    entries = []
    if library.unreadable or noted:
        aside = f"{count_subjects(library, done):,} of {count_subjects(library, noted):,} done" if done else ""
        entries.append(Filter("What to look at", heading=True, aside=aside))
    if library.unreadable:
        entries.append(Filter("Could not be read", len(library.unreadable), UNREADABLE, level=PROBLEM))
    for of, code in sorted(found, key=lambda k: (PROBLEM not in levels[k], ORDER.get(k[1], 99))):
        keeps = lambda item, code=code: any(f.code == code for f in item.findings) and undecided(item)  # noqa: E731
        level = PROBLEM if PROBLEM in levels[of, code] else "note"
        entries.append(Filter(names[of, code], counted(library, found[of, code]), of, keeps, level, code=code))
    return entries


def decided(library: Library) -> list[Filter]:
    entries = [Filter("Decided", heading=True)]
    for of, items in ((SCANS, library.series), (PHOTOS, library.photos)):
        for text, skip in (("Skipped", True), ("Kept", False)):
            own = lambda item, skip=skip: (d := library.decisions.of(library, item)) is not None and d.skip == skip  # noqa: E731
            if chosen := [i for i in items if own(i)]:
                entries.append(Filter(text if of == SCANS else f"{text} photos", counted(library, chosen), of, own))
    return entries


def kinds_of_images(library: Library, every_kind: bool) -> list[Filter]:
    """In a dataset the names of the sequences, such as flair; otherwise CT, MR and so on."""
    column = holdings(library).column if is_dataset(library) else {}

    def kind_of(series: Series) -> str:
        return column.get(id(series)) or series.kind

    groups: dict[str, list] = defaultdict(list)
    for s in library.series:
        groups[kind_of(s)].append(s)
    if len(groups) < 2:
        return []
    sizes = {name: counted(library, items) for name, items in groups.items()}
    order = sorted(groups, key=lambda name: -sizes[name])
    shown = order if every_kind or len(order) <= KINDS + 1 else order[:KINDS]
    entries = [Filter("Images", heading=True)]
    entries += [Filter(name, sizes[name], SCANS, partial(same, kind_of, name)) for name in shown]
    return entries + ([Filter(f"{len(order) - len(shown)} more kinds", of=MORE)] if len(shown) < len(order) else [])


def years(library: Library) -> list[Filter]:
    found = Counter(p.year or "No date" for p in library.photos)
    if len(found) < 2:
        return []
    year_of = lambda photo: photo.year or "No date"  # noqa: E731
    return [Filter("Year", heading=True), *(Filter(y, found[y], PHOTOS, partial(same, year_of, y)) for y in sorted(found, reverse=True))]


def same(get: Callable[[Any], str], wanted: str, item: Any) -> bool:
    return get(item) == wanted


class Sidebar(QListWidget):
    chosen = Signal(object)  # a Filter

    def __init__(self) -> None:
        super().__init__()
        self.library = Library("")
        self.every_kind = False
        self.setObjectName("sidebar")
        self.setItemDelegate(Entry(self))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.setAccessibleName("What to show")
        self.setMinimumWidth(222)
        self.currentItemChanged.connect(self.tell)

    def tell(self, item: QListWidgetItem | None) -> None:
        if not item:
            return
        entry: Filter = item.data(Qt.ItemDataRole.UserRole)
        if entry.of == MORE:
            before = self.row(item) - 1
            self.every_kind = True
            self.fill()
            self.setCurrentRow(before + 1)
            return
        self.chosen.emit(entry)

    def show_library(self, library: Library, stay: str = "") -> None:
        """The entry called `stay` is chosen again if it is still there, and otherwise the first one."""
        if library is not self.library:
            self.every_kind = False
        self.library = library
        where = self.verticalScrollBar().value()
        self.fill()
        self.blockSignals(True)
        self.setCurrentRow(max(0, self.row_of(stay)))
        self.blockSignals(False)
        if stay:
            self.verticalScrollBar().setValue(where)

    def fill(self) -> None:
        self.blockSignals(True)
        self.clear()
        for entry in filters_for(self.library, self.every_kind):
            item = QListWidgetItem(entry.text)
            item.setData(Qt.ItemDataRole.UserRole, entry)
            item.setToolTip("" if entry.heading or not entry.count else f"{entry.text}: {entry.count:,}")
            if entry.heading:
                item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.addItem(item)
        self.blockSignals(False)

    def row_of(self, text: str) -> int:
        """-1 if there is no such entry. Headings cannot be chosen."""
        return next((r for r in range(self.count()) if self.item(r).text() == text and self.item(r).flags()), -1)

    def choose(self, text: str) -> None:
        if (row := self.row_of(text)) >= 0:
            self.setCurrentRow(row)


class Entry(QStyledItemDelegate):
    """A sign for how serious it is, the name, and how many."""

    def sizeHint(self, option, index) -> QSize:
        heading = index.data(Qt.ItemDataRole.UserRole).heading
        return QSize(180, 42 if heading else 30)

    def paint(self, painter: QPainter, option, index) -> None:
        entry: Filter = index.data(Qt.ItemDataRole.UserRole)
        t, area = theme.current(), option.rect.adjusted(10, 0, -12, 0)
        painter.save()
        if entry.heading:
            low = area.adjusted(0, 0, 0, -7)
            painter.setPen(QColor(t.quiet))
            painter.drawText(low, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom, entry.aside)
            font = QFont(painter.font())
            font.setBold(True)
            painter.setFont(font)
            painter.drawText(low, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom, entry.text)
            painter.restore()
            return
        chosen = bool(option.state & QStyle.StateFlag.State_Selected)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        if chosen or option.state & QStyle.StateFlag.State_MouseOver:
            colour = QColor(t.accent if chosen else t.selected)
            painter.setBrush(colour)
            painter.drawRoundedRect(QRectF(option.rect).adjusted(0, 1, -4, -1), 6, 6)
        ink, quiet = (QColor(t.on_accent), QColor(t.on_accent)) if chosen else (QColor(t.ink), QColor(t.quiet))
        count = f"{entry.count:,}" if entry.count else ""
        room = painter.fontMetrics().horizontalAdvance(count) + 12
        painter.setPen(quiet)
        painter.drawText(area, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, count)
        left = area.x()
        if entry.level:
            if chosen:  # on the dark ground, the colours of the signs would not be seen
                painter.setBrush(QColor(t.surface))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(QRectF(left - 3, area.center().y() - 8, 17, 17))
            paint_sign(painter, left, area.center().y() + 0.5, entry.level)
            left += 19
        font = QFont(painter.font())
        font.setBold(chosen)
        painter.setFont(font)
        painter.setPen(QColor(t.accent) if entry.of == MORE and not chosen else ink)
        place = area.adjusted(left - area.x(), 0, -room, 0)
        text = painter.fontMetrics().elidedText(entry.text, Qt.TextElideMode.ElideRight, place.width())
        painter.drawText(place, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
        painter.restore()
