"""The left-hand side: what is in the folder, and what to look at. One click shows only that."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QStyle, QStyledItemDelegate

from scantidy.check.library import brief
from scantidy.gui import theme
from scantidy.model import PROBLEM, Library

SCANS, PHOTOS, UNREADABLE = "scans", "photos", "unreadable"


@dataclass(frozen=True, eq=False)
class Filter:
    text: str
    count: int = 0
    of: str = SCANS
    keeps: Callable[[Any], bool] = lambda item: True
    level: str = ""  # colour of the dot
    heading: bool = False


def filters_for(library: Library) -> list[Filter]:
    """Problems first, most serious on top; then the kinds of images."""
    entries = []

    def undecided(item) -> bool:
        return not library.decisions or library.decisions.of(library, item) is None

    if library.series:
        entries.append(Filter("All scans", len(library.series)))
    if library.photos:
        entries.append(Filter("All photos", len(library.photos), PHOTOS))
    counts: Counter[tuple[str, str]] = Counter()
    names, levels = {}, defaultdict(set)
    for of, items in ((SCANS, library.series), (PHOTOS, library.photos)):
        for item in items:
            if not undecided(item):
                continue  # somebody has looked at it
            for code in {f.code for f in item.findings}:
                finding = next(f for f in item.findings if f.code == code)
                counts[of, code] += 1
                names[of, code] = brief(finding)
                levels[of, code].add(finding.level)
    if library.unreadable or counts:
        entries.append(Filter("What to look at", heading=True))
    if library.unreadable:
        entries.append(Filter("Could not be read", len(library.unreadable), UNREADABLE, level=PROBLEM))
    for of, code in sorted(counts, key=lambda k: (PROBLEM not in levels[k], -counts[k])):
        keeps = lambda item, code=code: any(f.code == code for f in item.findings) and undecided(item)  # noqa: E731
        level = PROBLEM if PROBLEM in levels[of, code] else "note"
        entries.append(Filter(names[of, code], counts[of, code], of, keeps, level))
    if library.decisions:
        entries.append(Filter("Decided", heading=True))
        for of, items in ((SCANS, library.series), (PHOTOS, library.photos)):
            for text, skip in (("Skipped", True), ("Kept", False)):
                own = lambda item, skip=skip: (d := library.decisions.of(library, item)) is not None and d.skip == skip  # noqa: E731
                if count := sum(own(i) for i in items):
                    entries.append(Filter(text if of == SCANS else f"{text} photos", count, of, own))
    for of, title, groups in (
        (SCANS, "Kind", Counter(s.kind for s in library.series)),
        (PHOTOS, "Year", Counter(p.year or "No date" for p in library.photos)),
    ):
        if len(groups) > 1:
            entries.append(Filter(title, heading=True))
            order = sorted(groups, reverse=True) if of == PHOTOS else [name for name, _ in groups.most_common()]
            for name in order:
                keeps = lambda item, name=name: (getattr(item, "kind", None) or getattr(item, "year", "") or "No date") == name  # noqa: E731
                entries.append(Filter(name, groups[name], of, keeps))
    return entries


class Sidebar(QListWidget):
    chosen = Signal(object)  # a Filter

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("sidebar")
        self.setItemDelegate(Entry(self))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.setAccessibleName("What to show")
        self.setMinimumWidth(200)
        self.currentItemChanged.connect(self.tell)

    def tell(self, item: QListWidgetItem | None) -> None:
        if item:
            self.chosen.emit(item.data(Qt.ItemDataRole.UserRole))

    def show_library(self, library: Library, stay: str = "") -> None:
        """The entry called `stay` is chosen again if it is still there, and otherwise the first one."""
        self.blockSignals(True)
        self.clear()
        for entry in filters_for(library):
            item = QListWidgetItem(entry.text)
            item.setData(Qt.ItemDataRole.UserRole, entry)
            item.setToolTip("" if entry.heading else f"{entry.text}: {entry.count:,}")
            if entry.heading:
                item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.addItem(item)
        self.setCurrentRow(0)
        row = next((r for r in range(self.count()) if stay and self.item(r).text() == stay and self.item(r).flags()), 0)
        self.setCurrentRow(row)
        self.blockSignals(False)

    def choose(self, text: str) -> None:
        for row in range(self.count()):
            if self.item(row).text() == text and self.item(row).flags() & Qt.ItemFlag.ItemIsSelectable:
                self.setCurrentRow(row)


class Entry(QStyledItemDelegate):
    """A dot in the colour of the problem, the name, and how many."""

    def sizeHint(self, option, index) -> QSize:
        heading = index.data(Qt.ItemDataRole.UserRole).heading
        return QSize(180, 40 if heading else 30)

    def paint(self, painter: QPainter, option, index) -> None:
        entry: Filter = index.data(Qt.ItemDataRole.UserRole)
        t, area = theme.current(), option.rect.adjusted(12, 0, -12, 0)
        painter.save()
        if entry.heading:
            painter.setPen(QColor(t.quiet))
            painter.drawText(area.adjusted(0, 0, 0, -6), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom, entry.text)
            painter.restore()
            return
        chosen = bool(option.state & QStyle.StateFlag.State_Selected)
        if chosen:
            painter.fillRect(option.rect, QColor(t.selected))
            painter.fillRect(QRectF(option.rect.x(), option.rect.y(), 3, option.rect.height()), QColor(t.accent))
        count = f"{entry.count:,}"
        room = painter.fontMetrics().horizontalAdvance(count) + 12
        painter.setPen(QColor(t.quiet))
        painter.drawText(area, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, count)
        left = area.x()
        if entry.level:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(t.problem if entry.level == PROBLEM else t.note))
            painter.drawEllipse(QRectF(left, area.center().y() - 3, 8, 8))
            left += 16
        font = QFont(painter.font())
        font.setBold(chosen)
        painter.setFont(font)
        painter.setPen(QColor(t.ink))
        place = area.adjusted(left - area.x(), 0, -room, 0)
        text = painter.fontMetrics().elidedText(entry.text, Qt.TextElideMode.ElideRight, place.width())
        painter.drawText(place, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
        painter.restore()
