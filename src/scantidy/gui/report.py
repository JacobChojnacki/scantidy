"""The first page after opening: what is in the folder, is it in order, and what to do first."""

from __future__ import annotations

import os

from collections import Counter

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QFrame, QHBoxLayout, QScrollArea, QSizePolicy, QVBoxLayout, QWidget

from scantidy.check.advice import UNREADABLE as ABOUT_UNREADABLE
from scantidy.check.advice import advice
from scantidy.gui import theme
from scantidy.gui.basics import Sign, button, empty, label
from scantidy.gui.sidebar import UNREADABLE, Filter, filters_for
from scantidy.model import Library, human_size, plural
from scantidy.people import holdings, is_dataset, who_has

FIRST = 5  # kinds of findings shown at once
KINDS = 9


class Report(QScrollArea):
    show_me = Signal(str)  # the name of an entry on the left
    show_complete = Signal(object)  # only patients who have all of these
    look_closer = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.library = Library("")
        self.everything = False
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setAccessibleName("Overview")
        page = QWidget()
        page.setAutoFillBackground(False)
        self.title = label("", "title")
        self.about = label("", "quiet")
        self.checks, self.contents = Card(), Card()
        both = QHBoxLayout()
        both.setSpacing(16)
        both.addWidget(self.checks, 3, Qt.AlignmentFlag.AlignTop)
        both.addWidget(self.contents, 2, Qt.AlignmentFlag.AlignTop)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 6, 12, 12)
        layout.setSpacing(4)
        layout.addWidget(self.title)
        layout.addWidget(self.about)
        layout.addSpacing(14)
        layout.addLayout(both)
        layout.addStretch()
        self.setWidget(page)
        self.viewport().setAutoFillBackground(False)

    def show_library(self, library: Library, can_look: bool) -> None:
        if library is not self.library:
            self.everything = False
        self.library, self.can_look = library, can_look
        entries = [e for e in filters_for(library) if e.level]
        self.title.setText(headline(library, entries))
        self.about.setText(about(library))
        self.fill_checks(entries)
        self.fill_contents()

    # ---- what to look at

    def fill_checks(self, entries: list[Filter]) -> None:
        empty(self.checks.inside)
        add = self.checks.inside.addWidget
        shown = entries if self.everything or len(entries) <= FIRST + 1 else entries[:FIRST]
        for entry in shown:
            why, do = ABOUT_UNREADABLE if entry.of == UNREADABLE else advice(entry.code)
            unit = (
                "file" if entry.of == UNREADABLE else "photo" if entry.of == "photos" else "patient" if is_dataset(self.library) else "scan"
            )
            row = Row(entry, why, plural(entry.count, unit))
            row.setToolTip(do)
            row.pressed.connect(lambda name=entry.text: self.show_me.emit(name))
            add(row)
        if len(shown) < len(entries):
            more = button(f"Show {len(entries) - len(shown)} more", "link", self.show_everything)
            more.setContentsMargins(12, 0, 0, 0)
            add(more)
        if not entries:
            add(Plain("fine", "Slices, patients, segmentations and copies were checked. Nothing is wrong."))
        if self.can_look:
            closer = Plain(
                "", "The images themselves have not been looked at yet. That finds swapped names, cut heads and misplaced outlines."
            )
            closer.line.addWidget(button("Look at the images too", action=self.look_closer.emit))
            add(closer)

    def show_everything(self) -> None:
        self.everything = True
        self.show_library(self.library, self.can_look)

    # ---- what is in here

    def fill_contents(self) -> None:
        empty(self.contents.inside)
        library, add = self.library, self.contents.inside.addWidget
        add(label("What is in it", "heading"))
        if is_dataset(library):
            has = holdings(library)
            people = len(has.of)
            counts = {c: sum(c in own for own in has.of.values()) for c in has.columns}
            for name in sorted(counts, key=lambda c: -counts[c])[:KINDS]:
                add(Bar(name, counts[name], people, f"{counts[name]:,} of {people:,}"))
            usual = [c for c in has.columns if 2 * counts[c] >= people]
            complete = len(who_has(library, usual)) if len(usual) > 1 else 0
            if complete and complete < people:
                add(label(f"{plural(complete, 'patient has', 'patients have')} all of: {', '.join(usual)}."))
                add(button("Show only these", "link", lambda: self.show_complete.emit(usual)))
        else:
            kinds = Counter(s.kind for s in library.series)
            if library.photos:
                kinds["Photos"] = len(library.photos)
            most = max(kinds.values(), default=1)
            for name, count in kinds.most_common(KINDS):
                add(Bar(name, count, most, f"{count:,}"))
        if library.facts:
            names = [f.title for f in library.facts]
            more = f" and {len(names) - 4} more" if len(names) > 4 else ""
            add(label(f"Tables in the folder also say: {', '.join(names[:4])}{more}.", "quiet"))


def headline(library: Library, entries: list[Filter]) -> str:
    serious = sum(e.level == "problem" for e in entries)
    if serious:
        return f"{plural(serious, 'thing')} to sort out first"
    if entries:
        return "Usable, with a few things to know"
    if any(i.findings for i in library.items):
        return "You have looked at everything"
    return "Everything looks fine"


def about(library: Library) -> str:
    size = sum(i.size for i in library.items)
    parts = [plural(library.patient_count, "patient")] if library.patient_count else []
    parts += [plural(len(library.series), "scan")] if library.series else []
    parts += [plural(len(library.photos), "photo")] if library.photos else []
    name = os.path.basename(library.root) or library.root
    return f"“{name}” holds {' and '.join(filter(None, (', '.join(parts[:-1]), parts[-1])))}, {human_size(size)}." if parts else ""


class Card(QFrame):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("card")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self.inside = QVBoxLayout(self)
        self.inside.setContentsMargins(18, 14, 18, 16)
        self.inside.setSpacing(8)


class Row(QFrame):
    """One kind of finding: what it is, what harm it does, and for how many."""

    pressed = Signal()

    def __init__(self, entry: Filter, why: str, count: str) -> None:
        super().__init__()
        self.setObjectName("row")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAccessibleName(f"{entry.text}, {count}")
        self.setAccessibleDescription(why)
        texts = QVBoxLayout()
        texts.setSpacing(2)
        texts.addWidget(label(entry.text, "strong"))
        texts.addWidget(label(why, "quiet"))
        line = QHBoxLayout(self)
        line.setContentsMargins(6, 8, 6, 10)
        line.setSpacing(10)
        line.addWidget(Sign(entry.level, 20), 0, Qt.AlignmentFlag.AlignTop)
        line.addLayout(texts, 1)
        number = label(count, wrap=False)
        line.addWidget(number, 0, Qt.AlignmentFlag.AlignTop)
        line.addWidget(Arrow(), 0, Qt.AlignmentFlag.AlignTop)

    def mouseReleaseEvent(self, event) -> None:
        if self.rect().contains(event.position().toPoint()):
            self.pressed.emit()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.pressed.emit()
        else:
            super().keyPressEvent(event)


class Plain(QWidget):
    """A sentence with a sign."""

    def __init__(self, level: str, text: str) -> None:
        super().__init__()
        self.line = QHBoxLayout(self)
        self.line.setContentsMargins(6, 8, 6, 4)
        self.line.setSpacing(10)
        self.line.addWidget(Sign(level), 0, Qt.AlignmentFlag.AlignTop)
        self.line.addWidget(label(text, "" if level else "quiet"), 1)


class Arrow(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(12, 18)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor(theme.current().quiet))
        painter.drawLine(4, 5, 8, 9)
        painter.drawLine(8, 9, 4, 13)


class Bar(QWidget):
    """How many have it, as a bar. A bar that does not reach the end shows at once that something is missing."""

    def __init__(self, name: str, count: int, of: int, said: str) -> None:
        super().__init__()
        self.name, self.share, self.said = name, count / max(1, of), said
        self.setFixedHeight(34)
        self.setToolTip(f"{name}: {said}")
        self.setAccessibleName(f"{name}: {said}")

    def paintEvent(self, event) -> None:
        painter, t = QPainter(self), theme.current()
        text = QRectF(0, 0, self.width(), 20)
        painter.setPen(QColor(t.quiet))
        painter.drawText(text, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self.said)
        painter.setPen(QColor(t.ink))
        room = self.width() - painter.fontMetrics().horizontalAdvance(self.said) - 12
        painter.drawText(
            text, Qt.AlignmentFlag.AlignVCenter, painter.fontMetrics().elidedText(self.name, Qt.TextElideMode.ElideRight, room)
        )
        painter.fillRect(QRectF(0, 23, self.width(), 5), QColor(t.ground))
        painter.fillRect(QRectF(0, 23, self.width() * self.share, 5), QColor(t.slice))
