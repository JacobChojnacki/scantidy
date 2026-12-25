"""The row above the list: show only patients scanned in a certain way."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

from PySide6.QtCore import QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QCheckBox, QFileDialog, QHBoxLayout, QLayout, QLayoutItem, QMenu, QPushButton, QVBoxLayout, QWidget

from scantidy.decisions import say_skipped
from scantidy.fields import Fact, Field
from scantidy.gui.basics import MenuButton, StayingMenu, button, label
from scantidy.gui.more import MoreFields
from scantidy.model import Library, Series, plural
from scantidy.people import holdings
from scantidy.read.tables import main_facts
from scantidy.recipe import read_recipe, save_recipe, write_recipe
from scantidy.settings import SETTINGS, Choice, Setting, how_many, values_in


class SettingsRow(QWidget):
    """One menu with everything that differs in this folder, and a button for each thing that is chosen."""

    changed = Signal()
    skipped = Signal()  # an opened recipe skips somebody
    said = Signal(str)  # the words a recipe searches for

    def __init__(self) -> None:
        super().__init__()
        self.library = Library("")
        self.words = ""  # what is typed in the search box; part of a recipe
        self.choice = Choice()
        self.names: dict[Setting, dict[str, str]] = {}
        self.above = QWidget()
        self.line = Flow(self.above)
        self.split: dict[str, Any] = {}  # how to split, if a recipe says so
        self.needs = MenuButton("Must have")
        self.needs.setToolTip("Only patients who have all of these images")
        self.needs.setMenu(StayingMenu(self.needs))
        self.needs.menu().aboutToShow.connect(self.fill_needs)
        self.add = MenuButton("Filter")  # its place is beside the search
        self.add.setProperty("role", "")
        self.add.setToolTip("Only some patients: by their images, the scanner, a table in the folder, or an earlier choice")
        self.add.setMenu(QMenu(self.add))
        self.add.menu().aboutToShow.connect(self.offer)
        self.line.addWidget(self.needs)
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
        self.told = label("", "note")
        self.told.hide()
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
        both.addWidget(self.above)
        both.addWidget(self.below)
        both.addWidget(self.told)

    def show_library(self, library: Library) -> None:
        self.library, self.choice, self.split = library, Choice(), {}
        self.words = ""
        self.told.hide()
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
        self.add.setVisible(bool(library.series))
        self.refresh()

    def offer(self) -> None:
        """Everything one can choose by, in one menu. What is chosen gets a button of its own beside it."""
        menu = self.add.menu()
        menu.clear()
        if len(holdings(self.library).columns) > 1:
            menu.addMenu(self.needs.menu()).setText("Must have")
        for setting in self.names:
            menu.addMenu(self.buttons[setting].menu()).setText(setting.title)
        if self.facts:
            menu.addSeparator()
            for fact in self.facts:
                menu.addAction(fact.title.replace("&", "&&"), partial(self.choose_fact, fact))
        menu.addSeparator()
        menu.addAction("Any other field", lambda: self.open_more())
        menu.addSeparator()
        menu.addAction("Open a recipe", self.open_recipe)
        menu.addAction("Save this choice as a recipe", self.save_recipe).setEnabled(bool(self.choice))

    def choose_fact(self, fact: Fact) -> None:
        before = next((f for f in self.choice.fields if f.tag == fact.tag), None)
        self.open_more(before) if before else self.open_more(start=fact.fresh())

    def fill(self, setting: Setting) -> None:
        """The values, with the number of patients who are left with everything else that is chosen."""
        menu = self.buttons[setting].menu()
        menu.clear()
        left = dict(
            values_in(
                Choice(self.choice.wanted, self.choice.fields, self.choice.needs).pick(self.library.series, self.library, but=setting),
                setting,
                self.library,
            )
        )
        chosen = self.choice.wanted.get(setting, set())
        for value, name in self.names[setting].items():
            count = left.get(name, next((n for v, n in left.items() if v.casefold() == value), 0))
            action = QAction(f"{name.replace('&', '&&')}\t{count:,}", menu, checkable=True, checked=value in chosen)
            action.setEnabled(bool(count) or value in chosen)
            action.toggled.connect(lambda on, s=setting, v=value: self.set_value(s, v, on))
            menu.addAction(action)

    def fill_needs(self) -> None:
        """Kinds of images, with how many patients would be left if this one is needed as well."""
        menu = self.needs.menu()
        menu.clear()
        for name in [*holdings(self.library).columns, *(f.title for f in self.facts)]:
            with_it = Choice(self.choice.wanted, self.choice.fields, {*self.choice.needs, name}).pick(self.library.series, self.library)
            count = how_many(with_it, self.library)
            action = QAction(f"{name.replace('&', '&&')}\t{count:,}", menu, checkable=True, checked=name in self.choice.needs)
            action.setEnabled(bool(count) or name in self.choice.needs)
            action.toggled.connect(lambda on, n=name: self.set_need(n, on))
            menu.addAction(action)

    def set_need(self, name: str, on: bool) -> None:
        self.choice.needs.add(name) if on else self.choice.needs.discard(name)
        self.refresh()
        self.changed.emit()

    def save_recipe(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save this choice", "recipe.json", "Recipe (*.json)")
        if path:
            save_recipe(self.as_recipe(), path)

    def as_recipe(self) -> dict[str, Any]:
        return write_recipe(self.library, self.choice, self.words, self.split)

    def open_recipe(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open a recipe", "", "Recipe (*.json)")
        if path:
            self.use_recipe(path)

    def use_recipe(self, path: str) -> None:
        try:
            choice, recipe, notes = read_recipe(path, self.library)
        except ValueError as error:
            self.told.setText(str(error))
            self.told.show()
            return
        self.library.decisions.save()  # also what the recipe skips
        self.skipped.emit()
        self.choice, self.split = choice, dict(recipe.get("split") or {})
        self.whole.blockSignals(True)
        self.whole.setChecked(choice.whole)
        self.whole.blockSignals(False)
        for setting, values in choice.wanted.items():  # also what this folder does not have, so that it can be taken away
            self.names.setdefault(setting, {}).update({v: v for v in values if v not in self.names.get(setting, {})})
        self.told.setText("\n".join(notes))
        self.told.setVisible(bool(notes))
        self.refresh()
        self.said.emit(str(recipe.get("words", "")))
        self.changed.emit()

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
        self.choice.needs.clear()
        self.told.hide()
        self.refresh()
        self.changed.emit()

    def refresh(self) -> None:
        needs = sorted(self.choice.needs, key=str.casefold)
        more = f" +{len(needs) - 2}" if len(needs) > 2 else ""
        self.needs.setText(f"Must have: {', '.join(needs[:2])}{more}" if needs else "Must have")
        self.needs.setVisible(bool(needs))
        self.mark(self.needs, True)
        for setting, made in self.buttons.items():
            chosen = [name for value, name in self.names.get(setting, {}).items() if value in self.choice.wanted.get(setting, ())]
            more = f" +{len(chosen) - 1}" if len(chosen) > 1 else ""
            made.setText(f"{setting.title}: {chosen[0]}{more}" if chosen else setting.title)
            made.setVisible(bool(chosen))
            self.mark(made, True)
        for made in self.others:
            self.line.removeWidget(made)
            made.hide()
            made.deleteLater()
        self.others = []
        for wanted in self.choice.fields:
            self.add_button(f"{wanted.title}: {wanted.wanted()}", lambda f=wanted: self.open_more(f)).setProperty("on", True)
        for part in (self.above, self.below, self.whole, self.clear):
            part.setVisible(bool(self.choice))

    @staticmethod
    def mark(made: QPushButton, on: bool) -> None:
        if made.property("on") != on:
            made.setProperty("on", on)
            made.style().unpolish(made)
            made.style().polish(made)

    def add_button(self, text: str, action: Callable) -> QPushButton:
        made = button(text.replace("&", "&&"), "filter", action)
        self.line.addWidget(made)
        made.show()
        self.others.append(made)
        return made

    def count(self, rows: list[Series], searched: bool) -> None:
        """How much is left, as soon as something is chosen or searched for."""
        skipped = say_skipped(self.library, rows)
        self.counted.setText(
            f"{plural(how_many(rows, self.library), 'patient')}, {plural(len(rows), 'series', 'series')}"
            + (f", {skipped}" if skipped else "")
        )
        self.below.setVisible(searched or bool(self.choice))

    def pick(self, series: list[Series]) -> list[Series]:
        return self.choice.pick(series, self.library)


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
