"""The questions about a split: who is the test, how large it is, and what is spread evenly. The answer is seen before anything is saved."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import Any

from PySide6.QtCore import QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QSpinBox, QWidget

from scantidy.fields import Field
from scantidy.gui.basics import DropDown, MenuButton, StayingMenu, button, label
from scantidy.gui.more import MoreFields
from scantidy.gui.work import Work
from scantidy.learn.cases import PARTS
from scantidy.learn.divide import CHANCE, CHOSEN, EACH, GROUPS, LAST, Plan
from scantidy.learn.split import Arranged, arrange, counted, which
from scantidy.learn.traits import find_trait, traits_here
from scantidy.model import Library, Photo, Series, plural
from scantidy.settings import Choice

WAYS = [
    (CHANCE, "anyone, by chance", ""),
    (
        GROUPS,
        "whole groups",
        "Such as hospitals: nobody from a tested one is in training. Shows how a model does in a new place.",
    ),
    (CHOSEN, "those I choose", "For example one manufacturer, or everybody with thin slices. The rest is for training."),
    (LAST, "the newest or highest", "Train on the past, test on what came later."),
    (EACH, "each group in turn", "One round for each hospital or scanner: it is the test, all others are for training."),
]
ANY_FIELD = "Any other field…"
WAIT = 250  # ms after the last change


class Ways(QWidget):
    """Without `once`, as for nnU-Net, there are always rounds."""

    changed = Signal()  # something else is wanted
    seen = Signal()  # it is known what comes out

    def __init__(self, library: Library, once: bool = True, pictures: bool = False) -> None:
        super().__init__()
        self.library, self.once, self.pictures = library, once, pictures
        self.series: list[Series] = []
        self.photos: list[Photo] = []
        self.traits: list[Field] = []
        self.wanted: Field | None = None  # who is the test
        self.before = Plan()
        self.fits = False  # it can be done
        self.work: Work | None = None
        self.reading: Work | None = None
        self.quiet = False
        self.picked = False  # by hand, so another way does not change it
        grid = QGridLayout(self)
        grid.setContentsMargins(26, 6, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)

        self.way = DropDown()
        self.way.setAccessibleName("Who is the test")
        for way, text, _ in WAYS:
            self.way.addItem(text, way)
        self.by = DropDown()
        self.by.setAccessibleName("By what")
        self.values = button("Choose", "", self.choose)
        first = self.row(self.way, self.by, self.values)
        self.explained = label("", "quiet")

        self.often = DropDown()
        self.often.setAccessibleName("Once or in rounds")
        self.often.addItem("once", False)
        self.often.addItem("in rounds", True)
        self.shares = [self.number(name, share, 0, 98) for name, share in zip(("training", "validation", "test"), (70, 15, 15))]
        self.share_names = [label(name, "quiet", wrap=False) for name in ("training", "validation", "test %")]
        self.folds = self.number("How many rounds", 5, 2, 20)
        self.hold = self.number("Percent kept as a final test", 0, 0, 80)
        self.folds_name = label("rounds", "quiet", wrap=False)
        self.hold_name = label("final test %", "quiet", wrap=False)
        both = [w for pair in zip(self.shares, self.share_names) for w in pair]
        second = self.row(self.often, *both, self.folds, self.folds_name, self.hold, self.hold_name)

        self.even = MenuButton("nothing else")
        self.even.setAccessibleName("Also spread evenly")
        self.even.setMenu(StayingMenu(self.even))
        self.result = label("", "strong")
        self.told = label("", "quiet")
        self.names: dict[str, QWidget] = {}
        for n, (text, part) in enumerate(
            (
                ("Test on", first),
                ("", self.explained),
                ("Divide", second),
                ("Spread evenly", self.row(self.even)),
                ("", self.result),
                ("", self.told),
            )
        ):
            self.names[text] = label(text, wrap=False)
            if text:
                grid.addWidget(self.names[text], n, 0)
            grid.addWidget(part, n, 1)
        self.size_row = second

        self.timer = QTimer(self, singleShot=True, interval=WAIT)
        self.timer.timeout.connect(self.look)
        self.way.currentIndexChanged.connect(self.set_way)
        self.by.activated.connect(self.set_by)
        self.often.currentIndexChanged.connect(self.touch)
        for box in (*self.shares, self.folds, self.hold):
            box.valueChanged.connect(self.touch)
        self.arrange_rows()

    @staticmethod
    def row(*parts: QWidget) -> QWidget:
        made = QWidget()
        layout = QHBoxLayout(made)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        for part in parts:
            layout.addWidget(part)
        layout.addStretch()
        return made

    @staticmethod
    def number(name: str, value: int, low: int, high: int) -> QSpinBox:
        box = QSpinBox()
        box.setRange(low, high)
        box.setValue(value)
        box.setAccessibleName(name)
        box.setFixedWidth(58)
        box.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        return box

    # ---- what there is

    def show_items(self, series: list[Series], photos: list[Photo]) -> None:
        """Other patients are to be divided. What they can be divided by is looked up beside the window."""
        self.series, self.photos = which(series, photos, self.pictures)
        self.reading = self.replace(self.reading, Work(traits_here, self.library, self.series, self.photos), self.offer)
        self.touch()

    def offer(self, found: list[Field]) -> None:
        there = {f.title for f in found}
        own = [f for f in self.traits if f.title not in there and getattr(f, "asked_for", False)]
        self.traits = [*found, *own]
        self.fill_by(self.by.currentData())
        self.fill_even(self.ticked())
        self.touch()

    def fill_by(self, chosen: str | None) -> None:
        way = self.way.currentData()
        fitting = [f for f in self.traits if f.ranged or way != LAST]
        self.by.blockSignals(True)
        self.by.clear()
        for f in fitting:
            self.by.addItem(short(f.title), f.title)
        self.by.addItem(ANY_FIELD, ANY_FIELD)
        likely = next((f.title for f in fitting if f.title == "Study Date"), None) if way == LAST else self.likely(fitting)
        wanted = chosen if chosen in {f.title for f in fitting} else likely
        self.by.setCurrentIndex(self.by.findData(wanted) if wanted else -1)
        self.by.setPlaceholderText("by what?")
        self.by.blockSignals(False)

    @staticmethod
    def likely(fitting: Sequence[Field]) -> str | None:
        """A hospital or a scanner rather than a diagnosis."""
        most = max((len(f.found) for f in fitting), default=0)
        words = ("hospital", "site", "cent", "institut", "part 2 of", "manufacturer", "scanner", "folder")
        return next((f.title for w in words for f in fitting if w in f.title.casefold() and 2 * len(f.found) >= most), None)

    def fill_even(self, ticked: Sequence[str]) -> None:
        menu = self.even.menu()
        menu.clear()
        for f in self.traits:
            action = QAction(short(f.title).replace("&", "&&"), menu, checkable=True, checked=f.title in ticked)
            action.setData(f.title)
            action.toggled.connect(self.say_even)
            menu.addAction(action)
        if self.traits:
            menu.addSeparator()
        menu.addAction(ANY_FIELD, partial(self.ask_field, self.add_even))
        self.say_even()

    def ticked(self) -> list[str]:
        return [a.data() for a in self.even.menu().actions() if a.isChecked()] or list(self.before.even if not self.traits else ())

    def say_even(self) -> None:
        names = self.ticked()
        shown = ", ".join(short(n) for n in names[:3]) + (f" +{len(names) - 3}" if len(names) > 3 else "")
        self.even.setText(shown.replace("&", "&&") or "nothing else")
        self.touch()

    # ---- what is wanted

    def plan(self) -> Plan:
        way = self.way.currentData()
        rounds = not self.once or self.often.currentData()
        shares = tuple(box.value() for box in self.shares)
        kept = tuple(self.before.shares) if tuple(round(s) for s in self.before.shares) == shares else shares
        test = self.wanted.asked() if way == CHOSEN and self.wanted else ()
        return Plan(
            shares=kept,
            folds=0 if way == EACH else self.folds.value() if rounds else 0,
            hold=self.hold.value() if rounds and way not in (CHOSEN, EACH) else 0,
            seed=self.before.seed,
            even=tuple(self.ticked()),
            way=way,
            by=(self.by.currentData() or "") if way != CHANCE else "",
            test=test,
        )

    def use(self, said: dict[str, Any]) -> None:
        """As a recipe says."""
        plan = self.before = Plan.from_recipe(said)
        self.quiet = True
        for box, share in zip(self.shares, plan.shares):
            box.setValue(round(share))
        self.often.setCurrentIndex(int(bool(plan.folds)))
        self.folds.setValue(plan.folds or 5)
        self.hold.setValue(round(plan.hold))
        self.way.setCurrentIndex(self.way.findData(plan.way))
        for name in dict.fromkeys((*plan.even, *([plan.by] if plan.by else []))):
            self.keep(find_trait(name, self.library, self.library.series, self.library.photos))
        self.fill_by(plan.by)
        self.fill_even(plan.even)
        if plan.test:
            wanted = next(f for f in self.traits if f.title == self.by.currentData()).fresh()
            for value in plan.test:
                if ".." in value:
                    wanted.limit(*value.split("..", 1))
                else:
                    wanted.values.add({"not stored": "", "any": "*"}.get(value, value.casefold()))
            self.set_wanted(wanted)
        self.quiet = False
        self.arrange_rows()
        self.touch()

    def keep(self, trait: Field) -> None:
        """Asked for by name, so it stays in the lists."""
        if trait.title not in {f.title for f in self.traits}:
            trait.asked_for = True  # type: ignore[attr-defined]
            self.traits.append(trait)

    def set_way(self, *_) -> None:
        self.fill_by(self.by.currentData() if self.picked or self.quiet else None)
        self.wanted = None
        self.arrange_rows()
        self.touch()

    def set_by(self, *_) -> None:
        self.wanted, self.picked = None, True
        if self.by.currentData() == ANY_FIELD:
            self.by.setCurrentIndex(-1)
            self.ask_field(self.add_by)
        self.arrange_rows()
        self.touch()

    def ask_field(self, then) -> None:
        dialog = MoreFields(self.library, Choice(), parent=self, only="Divide by this")
        dialog.chosen.connect(then)
        dialog.open()

    def add_by(self, trait: Field) -> None:
        self.keep(trait)
        self.fill_by(trait.title)
        self.fill_even(self.ticked())
        self.arrange_rows()
        self.touch()

    def add_even(self, trait: Field) -> None:
        self.keep(trait)
        self.fill_by(self.by.currentData())
        self.fill_even([*self.ticked(), trait.title])

    def choose(self) -> None:
        trait = next((f for f in self.traits if f.title == self.by.currentData()), None)
        if trait:
            dialog = MoreFields(self.library, Choice(), start=self.wanted or trait.fresh(), parent=self, done="These are the test")
            dialog.chosen.connect(self.set_wanted)
            dialog.open()

    def set_wanted(self, wanted: Field) -> None:
        self.wanted = wanted
        self.arrange_rows()
        self.touch()

    def arrange_rows(self) -> None:
        way = self.way.currentData()
        rounds = not self.once or bool(self.often.currentData())
        self.by.setVisible(way != CHANCE)
        self.values.setVisible(way == CHOSEN)
        self.values.setEnabled(self.by.currentIndex() >= 0)
        self.values.setText(self.wanted.wanted().replace("&", "&&") if self.wanted else "Choose who")
        self.explained.setText(next(text for w, _, text in WAYS if w == way))
        self.explained.setVisible(way != CHANCE)
        for part in (self.size_row, self.names["Divide"]):
            part.setVisible(way != EACH)
        self.often.setVisible(self.once)
        for n, (box, name) in enumerate(zip(self.shares, self.share_names)):
            for part in (box, name):
                part.setVisible(not rounds and not (n == 2 and way == CHOSEN))
        self.share_names[1].setText("validation %" if way == CHOSEN else "validation")
        self.folds.setVisible(rounds)
        self.folds_name.setVisible(not self.once)
        for part in (self.hold, self.hold_name):
            part.setVisible(rounds and way != CHOSEN)

    # ---- what comes out

    def touch(self, *_) -> None:
        if not self.quiet:
            self.arrange_rows()
            self.fits = False
            self.timer.start()
            self.changed.emit()

    def look(self) -> None:
        plan = self.plan()
        try:
            plan.check()
        except ValueError as error:
            self.replace(self.work, None, None)
            self.work = None
            self.show_error(str(error))
            return
        task = Work(arrange, self.library, self.series, self.photos, plan, look=False)
        self.work = self.replace(self.work, task, self.show_result)

    def replace(self, before: Work | None, after: Work | None, then) -> Work | None:
        """Only the last answer counts."""
        if before:
            before.disconnect(self)
            before.end()
        if after:
            after.done.connect(then)
            after.failed.connect(self.show_error)
            after.start()
        return after

    def show_result(self, made: Arranged) -> None:
        self.fits = True
        counts = {part: groups for part, (groups, _) in counted(made.cases).items()}
        unit = "patient" if self.library.patient_count else "group"
        if set(counts) <= set(PARTS):
            shown = [f"{counts.get(p, 0):,} {name}" for p, name in zip(PARTS, ("training", "validation", "test")) if p in counts]
            text = f"{plural(sum(counts.values()), unit)}: {', '.join(shown)}"
        else:
            folds = {p: n for p, n in counts.items() if p != "test"}
            low, high = min(folds.values()), max(folds.values())
            text = f"{len(folds)} rounds with {low:,}" + (f" to {high:,}" if high > low else "") + f" {unit}s each"
            if made.told.names:
                named = [f"{name} {counts[p]:,}" for p, name in made.told.names.items()]
                text = f"{len(folds)} rounds: {', '.join(named[:6])}" + (f" and {len(named) - 6} more" if len(named) > 6 else "")
            text += f", and {counts['test']:,} for a final test" if "test" in counts else ""
        self.result.setText(text)
        self.result.setProperty("role", "strong")
        told = [n for n in made.told.notes if made.by and n.startswith((f"{made.by.title} in ", "In the order of"))][:1]
        told = [t.split(";")[0].rstrip(".") + "." for t in told if not made.told.names]  # the test comes first, and only that is new here
        self.told.setText("\n".join([*told, *(f"Careful: {w}" for w in made.told.warnings[:1])]))
        self.finish_look()

    def show_error(self, text: str) -> None:
        self.fits = False
        self.result.setText(text)
        self.result.setProperty("role", "note")
        self.told.setText("")
        self.finish_look()

    def finish_look(self) -> None:
        self.result.style().unpolish(self.result)
        self.result.style().polish(self.result)
        self.told.setVisible(bool(self.told.text()))
        for text in (self.result, self.told, self.explained):
            text.setMinimumHeight(0)  # it was as tall as the text before
        self.seen.emit()

    def end(self) -> None:
        self.timer.stop()
        for work in (self.work, self.reading):
            if work and work.isRunning():
                work.disconnect(self)
                work.end()
                work.wait(5000)


def short(title: str) -> str:
    """The example in brackets says enough: “Part 2 of the patient ID (TCGA-DU-…)”."""
    return title if len(title) <= 44 else title[:42] + "…"
