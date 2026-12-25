"""The row above the list: show only patients scanned in a certain way."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLayout, QLayoutItem, QMenu, QPushButton, QVBoxLayout, QWidget

from scantidy.fields import Fact, Field
from scantidy.gui.basics import MenuButton, button, label
from scantidy.gui.more import MoreFields
from scantidy.model import Library, Series, plural
from scantidy.read.tables import main_facts
from scantidy.settings import SETTINGS, Choice, Setting, how_many, values_in


class SettingsRow(QWidget):
    """One button per setting that differs in this folder. Settings that are the same everywhere choose nothing."""

    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.library = Library("")
        self.choice = Choice()
        self.names: dict[Setting, dict[str, str]] = {}
        above = QWidget()
        self.line = Flow(above)
        self.buttons: dict[Setting, QPushButton] = {}
        for setting in SETTINGS:
            made = MenuButton(setting.title)
            menu = StayingMenu(made)
            menu.aboutToShow.connect(lambda s=setting: self.fill(s))
            made.setMenu(menu)
            self.buttons[setting] = made
            self.line.addWidget(made)
        self.facts: list[Fact] = []
        self.others: list[QPushButton] = []
        self.more = button("More fields", "filter", self.open_more)
        self.more.setToolTip("Any field of the DICOM files, and what tables in the folder say about the patients")
        self.line.addWidget(self.more)
        self.whole = QCheckBox("Everything of these patients")
        self.whole.setToolTip("Also their other scans, slides and segmentations, so that each patient stays complete")
        self.whole.toggled.connect(self.set_whole)
        self.clear = button("Clear", "link", self.reset)
        self.counted = label("", "quiet", wrap=False)
        self.below = QWidget()
        second = QHBoxLayout(self.below)
        second.setContentsMargins(0, 0, 0, 0)
        second.setSpacing(16)
        second.addWidget(self.counted)
        second.addWidget(self.whole)
        second.addWidget(self.clear)
        second.addStretch()
        both = QVBoxLayout(self)
        both.setContentsMargins(0, 0, 0, 0)
        both.setSpacing(4)
        both.addWidget(above)
        both.addWidget(self.below)

    def show_library(self, library: Library) -> None:
        self.library, self.choice = library, Choice()
        self.whole.blockSignals(True)
        self.whole.setChecked(False)
        self.whole.blockSignals(False)
        self.names = {}
        for setting in SETTINGS:
            values = values_in(library.series, setting, library)
            kinds = {s.kind for s in library.series if setting.of(s)}  # a slide has no thickness, so it cannot differ in it
            everywhere = len(values) == 1 and all(setting.of(s) for s in library.series if s.kind in kinds)
            if values and not everywhere:
                self.names[setting] = {name.casefold(): name for name, _ in values}
        self.facts = main_facts(library)
        self.more.setVisible(bool(library.series))
        self.refresh()

    def fill(self, setting: Setting) -> None:
        """The values, with the number of patients who are left with everything else that is chosen."""
        menu = self.buttons[setting].menu()
        menu.clear()
        left = dict(
            values_in(
                Choice(self.choice.wanted, self.choice.fields).pick(self.library.series, self.library, but=setting), setting, self.library
            )
        )
        chosen = self.choice.wanted.get(setting, set())
        for value, name in self.names[setting].items():
            count = left.get(name, next((n for v, n in left.items() if v.casefold() == value), 0))
            action = QAction(f"{name.replace('&', '&&')}\t{count:,}", menu, checkable=True, checked=value in chosen)
            action.setEnabled(bool(count) or value in chosen)
            action.toggled.connect(lambda on, s=setting, v=value: self.set_value(s, v, on))
            menu.addAction(action)

    def set_value(self, setting: Setting, value: str, on: bool) -> None:
        values = self.choice.wanted.setdefault(setting, set())
        values.add(value) if on else values.discard(value)
        self.refresh()
        self.changed.emit()

    def open_more(self, change: Field | None = None, start: Field | None = None) -> None:
        dialog = MoreFields(self.library, self.choice, change, start, self)
        dialog.chosen.connect(lambda made: self.set_field(change, made))
        dialog.removed.connect(lambda old: self.set_field(old, None))
        dialog.open()

    def set_field(self, old: Field | None, new: Field | None) -> None:
        """One button per field: choosing the same field again replaces it."""
        kept = [f for f in self.choice.fields if f is not old and (new is None or f.tag != new.tag)]
        self.choice.fields[:] = [*kept, *([new] if new else [])]
        self.refresh()
        self.changed.emit()

    def set_whole(self, on: bool) -> None:
        self.choice.whole = on
        self.changed.emit()

    def reset(self) -> None:
        self.choice.wanted.clear()
        self.choice.fields.clear()
        self.refresh()
        self.changed.emit()

    def refresh(self) -> None:
        for setting, made in self.buttons.items():
            chosen = [name for value, name in self.names.get(setting, {}).items() if value in self.choice.wanted.get(setting, ())]
            more = f" +{len(chosen) - 1}" if len(chosen) > 1 else ""
            made.setText(f"{setting.title}: {chosen[0]}{more}" if chosen else setting.title)
            made.setVisible(setting in self.names)
            if made.property("on") != bool(chosen):
                made.setProperty("on", bool(chosen))
                made.style().unpolish(made)
                made.style().polish(made)
        for made in self.others:
            self.line.removeWidget(made)
            made.hide()
            made.deleteLater()
        self.others = []
        taken = {f.tag for f in self.choice.fields}
        for fact in self.facts:
            if fact.tag not in taken:
                self.add_button(fact.title, lambda f=fact: self.open_more(start=f.fresh()))
        self.line.removeWidget(self.more)
        self.line.addWidget(self.more)
        for wanted in self.choice.fields:
            self.add_button(f"{wanted.title}: {wanted.wanted()}", lambda f=wanted: self.open_more(f)).setProperty("on", True)
        for part in (self.below, self.whole, self.clear):
            part.setVisible(bool(self.choice))

    def add_button(self, text: str, action: Callable) -> QPushButton:
        made = button(text.replace("&", "&&"), "filter", action)
        self.line.addWidget(made)
        made.show()
        self.others.append(made)
        return made

    def count(self, rows: list[Series], searched: bool) -> None:
        """How much is left, as soon as something is chosen or searched for."""
        self.counted.setText(f"{plural(how_many(rows, self.library), 'patient')}, {plural(len(rows), 'series', 'series')}")
        self.below.setVisible(searched or bool(self.choice))

    def pick(self, series: list[Series]) -> list[Series]:
        return self.choice.pick(series, self.library)


class StayingMenu(QMenu):
    """Stays open while values are ticked: often more than one is wanted."""

    def mouseReleaseEvent(self, event) -> None:
        action = self.activeAction()
        if action and action.isEnabled() and action.isCheckable():
            action.trigger()
        else:
            super().mouseReleaseEvent(event)


class Flow(QLayout):
    """Side by side, and on a new line when the window is narrow."""

    GAP = 6

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setContentsMargins(0, 0, 0, 0)
        self.items: list[QLayoutItem] = []

    def addItem(self, item: QLayoutItem) -> None:
        self.items.append(item)

    def count(self) -> int:
        return len(self.items)

    def itemAt(self, index: int) -> QLayoutItem | None:
        return self.items[index] if 0 <= index < len(self.items) else None

    def takeAt(self, index: int) -> QLayoutItem | None:
        return self.items.pop(index) if 0 <= index < len(self.items) else None

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self.place(QRect(0, 0, width, 0), only_measure=True)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        sizes = [i.sizeHint() for i in self.items if not i.isEmpty()]
        return QSize(max((s.width() for s in sizes), default=0), max((s.height() for s in sizes), default=0))

    def expandingDirections(self) -> Qt.Orientation:
        return Qt.Orientation(0)

    def setGeometry(self, area: QRect) -> None:
        super().setGeometry(area)
        self.place(area)

    def place(self, area: QRect, only_measure: bool = False) -> int:
        x, y, height = area.x(), area.y(), 0
        for item in self.items:
            if item.isEmpty():
                continue
            size = item.sizeHint()
            if x > area.x() and x + size.width() > area.right() + 1:
                x, y, height = area.x(), y + height + self.GAP, 0
            if not only_measure:
                item.setGeometry(QRect(QPoint(x, y), size))
            x, height = x + size.width() + self.GAP, max(height, size.height())
        return y + height - area.y()
