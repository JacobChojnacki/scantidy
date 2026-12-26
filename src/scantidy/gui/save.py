"""The one dialog for saving: what kind of copy, of what, and where."""

from __future__ import annotations

import os

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSettings, QStandardPaths, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)  # fmt: skip

from scantidy.clean.header import Options
from scantidy.gui.basics import DropDown, MenuButton, Sign, StayingMenu, button, empty, label
from scantidy.gui.report import Bar
from scantidy.gui.ways import Ways
from scantidy.gui.work import Work
from scantidy.learn.divide import Plan
from scantidy.learn.shortcuts import Shortcut, find_shortcuts
from scantidy.learn.split import save_split
from scantidy.model import Library, Photo, Series, human_size, plural
from scantidy.read.tables import main_facts
from scantidy.save.files import Result, new_folder
from scantidy.save.formats import FORMATS, ORIENTATIONS
from scantidy.save.formats import USUAL as USUAL_FORMAT
from scantidy.save.nnunet import USUAL, cases_of, save_nnunet, usual_images
from scantidy.save.private import save_without_details
from scantidy.save.sorted import save_sorted
from scantidy.save.tables import held_back_table, save_patient_table, save_photo_table, save_series_table, save_structure_table
from scantidy.save.volumes import save_volumes

Scope = tuple[str, list[Series], list[Photo]]
SORTED, PRIVATE, VOLUMES, SPLIT, TABLE, NNUNET = range(6)
COPIES = (SORTED, PRIVATE, TABLE)
TRAINING = (SPLIT, VOLUMES, NNUNET)


@dataclass(frozen=True)
class Kind:
    title: str
    text: str
    action: str
    doing: str = "Saving"


KINDS = [
    Kind("Sorted copy", "To keep. Folders by type, patient and study; every file is compared with the original.", "Save sorted copy"),
    Kind(
        "Copy without patient details",
        "To share. Removes names, IDs, dates, hospital, place, slide labels, and writing inside images.",
        "Save copy for sharing",
        "Cleaning",
    ),
    Kind(
        "Volumes for research",
        "To train or measure. Each scan as one file, segmentations on the same grid, patients as codes.",
        "Save volumes",
        "Building volume",
    ),
    Kind(
        "Split into training, validation and test",
        "To test a model honestly. One patient, with all kinds of images, and equal images always stay in one part.",
        "Save split",
        "Comparing",
    ),
    Kind(
        "Table",
        "To count. CSV files for Excel, R or Python: patients, scans, marked structures and photos, with all problems.",
        "Save table",
    ),
    Kind(
        "Folder for nnU-Net",
        "To train nnU-Net on this computer. Images, segmentations, dataset.json and 5 rounds, as it wants them. Faces and file names stay.",
        "Save for nnU-Net",
        "Writing",
    ),
]


def save_table(library: Library, series: list[Series], photos: list[Photo], parent: str, progress, stop) -> Result:
    folder = new_folder(parent, f"scantidy table {date.today()}")
    folder.mkdir()
    tables: dict[str, tuple[Callable, list]] = {"series.csv": (save_series_table, series), "photos.csv": (save_photo_table, photos)}
    tables["patients.csv"] = (lambda items, path: save_patient_table(library, items, path)), series
    tables["structures.csv"] = save_structure_table, [s for s in series if s.is_mask]
    used = {name: (save, items) for name, (save, items) in tables.items() if items}
    for name, (save, items) in used.items():
        save(items, folder / name)
    return Result(folder, saved=len(used))


def place_to_save() -> str:
    """Where the last copy went, or the documents of the user. Always shown before anything is written."""
    home = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
    before = str(QSettings().value("save_to", home))
    return before if os.path.isdir(before) else home if os.path.isdir(home) else ""


class SaveDialog(QDialog):
    look_at = Signal(str)  # the folder of the copy, to be opened in the window

    def __init__(
        self,
        library: Library,
        scopes: list[Scope],
        parent: QWidget | None = None,
        pictures: bool = False,
        offered: tuple[int, ...] = COPIES,
        recipes: Sequence[dict[str, Any] | None] = (),
        split: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(parent)
        self.pictures = pictures  # the photo list was in front
        self.offered, self.recipes, self.split = offered, recipes, split or {}
        self.setWindowTitle("Save a copy" if SORTED in offered else "Prepare for training")
        self.setMinimumWidth(640 if SORTED in offered else 700)
        self.library, self.scopes = library, scopes
        self.work: Work | None = None
        self.outcome: Result | None = None
        self.pages = QStackedWidget()
        self.choice = self.build_choice()
        self.pages.addWidget(self.choice)
        self.pages.addWidget(self.build_progress())
        self.pages.addWidget(self.build_result())
        QVBoxLayout(self).addWidget(self.pages)
        self.refresh()

    # ---- first page: the choice

    def build_choice(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(8)
        layout.addWidget(label(self.windowTitle(), "title"))
        self.scope = DropDown()
        self.scope.addItems([name for name, _, _ in self.scopes])
        self.scope.setCurrentIndex(len(self.scopes) - 1)
        self.scope.setAccessibleName("What to save")
        self.amount = label("", "quiet", wrap=False)
        above = QHBoxLayout()
        above.setSpacing(10)
        if len(self.scopes) > 1:
            above.addWidget(self.scope)
        else:
            above.addWidget(label(self.scopes[0][0], wrap=False))
        above.addWidget(self.amount)
        above.addStretch()
        layout.addLayout(above)
        layout.addSpacing(6)
        self.kinds = QButtonGroup(self)
        self.frames: list[Choice] = []
        for number, kind in enumerate(KINDS):
            frame = Choice(kind)
            self.kinds.addButton(frame.radio, number)
            self.frames.append(frame)
            frame.setVisible(number in self.offered)
        for number in self.offered:
            layout.addWidget(self.frames[number])
        for number, frame in enumerate(self.frames):
            if number not in self.offered:
                frame.setParent(page)
                frame.hide()

        self.research = QCheckBox("Keep what research needs")
        self.research.setToolTip("Sex, age, size, weight, safe words of the series names, and dates moved by a secret number of days")
        self.research_text = label(
            "Sex, age, size, weight and series names stay. Dates are moved, so the time between visits stays true.", "quiet"
        )
        self.faces = QCheckBox("Hide faces")
        self.faces.setChecked(True)
        self.faces_text = label("Removes the face from head scans and covers faces in photos. The brain stays untouched.", "quiet")
        self.extra = QWidget()
        inside = QVBoxLayout(self.extra)
        inside.setContentsMargins(26, 6, 0, 0)
        inside.setSpacing(3)
        for box, text in ((self.research, self.research_text), (self.faces, self.faces_text)):
            inside.addWidget(box)
            text.setContentsMargins(26, 0, 0, 4)
            inside.addWidget(text)

        self.tables = MenuButton("nothing")
        menu = StayingMenu(self.tables)
        for fact in self.library.facts:
            if fact.shareable:
                action = QAction(fact.title.replace("&", "&&"), menu, checkable=True)
                action.setData(fact.title)
                action.toggled.connect(self.say_tables)
                menu.addAction(action)
        self.tables.setMenu(menu)
        self.about = QWidget()
        line = QHBoxLayout(self.about)
        line.setContentsMargins(0, 2, 0, 0)
        line.addWidget(label("Add from tables", wrap=False))
        line.addWidget(self.tables)
        line.addStretch()
        self.about.setToolTip("Writes what a table in the folder says about the patients to patients.csv, under their codes")
        inside.addWidget(self.about)

        self.format = DropDown()
        self.format.setAccessibleName("Format")
        for ending, one in FORMATS.items():
            self.format.addItem(one.title, ending)
        self.format.setCurrentIndex(max(0, self.format.findData(QSettings().value("volume_format", USUAL_FORMAT))))
        self.format_text = label("", "quiet")
        self.format.currentIndexChanged.connect(self.say_format)
        self.axes = DropDown()  # always starts with “as scanned”: whoever wants something else says so each time
        self.axes.setAccessibleName("Orientation")
        for code, one in ORIENTATIONS.items():
            self.axes.addItem(one.title, code)
        self.axes_text = label("", "quiet")
        self.axes.currentIndexChanged.connect(self.say_format)
        self.file_kind = QWidget()
        chosen = QGridLayout(self.file_kind)
        chosen.setContentsMargins(26, 6, 0, 0)
        chosen.setColumnStretch(2, 1)
        for row_number, (name, field, text) in enumerate(
            (("Format", self.format, self.format_text), ("Orientation", self.axes, self.axes_text))
        ):
            chosen.addWidget(label(name, wrap=False), row_number, 0)
            chosen.addWidget(field, row_number, 1)
            chosen.addWidget(text, row_number, 2)
        self.frames[VOLUMES].inside.addWidget(self.file_kind)
        self.say_format()

        self.images = MenuButton("")
        images = StayingMenu(self.images)
        cases = cases_of(self.library, self.library.series) if NNUNET in self.offered else []
        for name, count in usual_images(cases):
            action = QAction(f"{name.replace('&', '&&')}\t{count:,}", images, checkable=True, checked=count >= USUAL * len(cases))
            action.setData(name)
            action.toggled.connect(self.say_images)
            images.addAction(action)
        self.images.setMenu(images)
        self.kinds_used = QWidget()
        used = QHBoxLayout(self.kinds_used)
        used.setContentsMargins(26, 6, 0, 0)
        used.addWidget(label("Images", wrap=False))
        used.addWidget(self.images)
        used.addStretch()
        self.frames[NNUNET].inside.addWidget(self.kinds_used)
        self.say_images()

        self.ways = {SPLIT: Ways(self.library, pictures=self.pictures), NNUNET: Ways(self.library, once=False)}
        for number, ways in self.ways.items():
            self.frames[number].inside.addWidget(ways)
            ways.changed.connect(self.refresh)
            ways.seen.connect(self.refresh)
            ways.changed.connect(lambda: self.warn(self.shortcuts))
        self.filled: dict[int, int] = {}  # which scope the questions of each kind are about
        self.warned = label("", "note")
        self.warned.setContentsMargins(26, 6, 0, 0)
        self.warned.hide()
        self.frames[SPLIT].inside.addWidget(self.warned)
        self.shortcuts: list[Shortcut] = []
        self.watching: Work | None = None
        if SPLIT in self.offered and self.library.facts and self.library.series:
            main = main_facts(self.library)
            facts = [*main, *(f for f in self.library.facts if f.spreads and f not in main)][:40]
            self.watching = Work(find_shortcuts, self.library, self.library.series, facts)
            self.watching.done.connect(self.warn)
            self.watching.start()
        row = QHBoxLayout()
        row.setSpacing(8)
        self.place = place_to_save()
        self.where = label("", wrap=False)
        self.error = label("", "problem")
        self.error.hide()
        self.go = button("", "main", self.start)
        self.go.setDefault(True)
        row.addWidget(label("Save in", "quiet", wrap=False))
        row.addWidget(self.where)
        row.addWidget(button("Change", "link", self.change_place))
        row.addStretch()
        row.addWidget(button("Cancel", action=self.reject))
        row.addWidget(self.go)
        layout.addStretch()
        layout.addSpacing(4)
        layout.addWidget(self.error)
        layout.addLayout(row)
        self.show_place()
        for ways in self.ways.values() if self.split else ():  # an opened recipe says how
            try:
                ways.use(self.split)
            except ValueError as error:
                self.show_error(str(error))
        self.kinds.button(self.offered[0]).setChecked(True)
        self.kinds.idToggled.connect(lambda *_: self.refresh())
        self.scope.currentIndexChanged.connect(lambda *_: self.refresh())
        return page

    def refresh(self) -> None:
        kind = self.kinds.checkedId()
        _, series, photos = self.scopes[self.scope.currentIndex()]
        for number, frame in enumerate(self.frames):
            frame.mark(number == kind)
        if kind in (PRIVATE, VOLUMES):
            self.frames[kind].inside.addWidget(self.extra)  # the same two questions for both
        self.extra.setVisible(kind in (PRIVATE, VOLUMES))
        self.file_kind.setVisible(kind == VOLUMES)
        self.about.setVisible(bool(series) and bool(self.tables.menu().actions()))
        for number, ways in self.ways.items():
            ways.setVisible(number == kind)
        if kind in (SPLIT, NNUNET):
            if self.filled.get(kind) != self.scope.currentIndex():
                self.filled[kind] = self.scope.currentIndex()
                marked = {id(s): s for j in cases_of(self.library, series) for s in (j.mask, *j.images.values())} if kind == NNUNET else {}
                self.ways[kind].show_items([*marked.values()] if kind == NNUNET else series, photos if kind == SPLIT else [])
            self.frames[kind].inside.addWidget(self.warned)
        self.warned.setVisible(kind in (SPLIT, NNUNET) and bool(self.warned.text()))
        self.kinds_used.setVisible(kind == NNUNET and bool(self.images.menu().actions()))
        for widget in (self.research, self.research_text):
            widget.setVisible(bool(series) and kind == PRIVATE)
        size = sum(s.size for s in series) + sum(p.size for p in photos)
        self.amount.setText("" if kind in (TABLE, SPLIT, VOLUMES, NNUNET) else human_size(size))
        self.go.setText(KINDS[kind].action)
        able = bool(self.used_images()) if kind == NNUNET else bool(series or (photos and kind != VOLUMES))
        self.go.setEnabled(able and (kind not in self.ways or self.ways[kind].fits))
        QTimer.singleShot(0, self.fit)

    def warn(self, found: list[Shortcut]) -> None:
        """What a model could learn instead of the disease: about the chosen column, or else about the main ones."""
        self.shortcuts = found
        plan = self.ways[self.kinds.checkedId()].plan() if hasattr(self, "go") and self.kinds.checkedId() in self.ways else Plan()
        main = [*plan.even] or [f.title for f in main_facts(self.library)]
        told = [s for s in found if s.fact in main and s.by != plan.by]  # who is tested on unseen hospitals has done something about it
        self.warned.setText(f"Careful: {told[0].text()}" if told else "")
        if hasattr(self, "go"):
            self.warned.setVisible(self.kinds.checkedId() in self.ways and bool(told))
            QTimer.singleShot(0, self.fit)

    def done(self, result: int) -> None:
        if self.watching and self.watching.isRunning():
            self.watching.done.disconnect()
            self.watching.end()
            self.watching.wait(5000)
        for ways in self.ways.values():
            ways.end()
        super().done(result)

    def used_images(self) -> list[str]:
        return [a.data() for a in self.images.menu().actions() if a.isChecked()]

    def say_images(self) -> None:
        used = self.used_images()
        there = bool(self.images.menu().actions())
        self.images.setText(", ".join(used).replace("&", "&&") or ("none chosen" if there else "no segmentation lies on a scan here"))
        if hasattr(self, "go"):
            self.refresh()

    def added(self) -> list[str]:
        return [a.data() for a in self.tables.menu().actions() if a.isChecked()]

    def say_tables(self) -> None:
        added = self.added()
        self.tables.setText((added[0] + (f" +{len(added) - 1}" if len(added) > 1 else "")).replace("&", "&&") if added else "nothing")

    def fit(self) -> None:
        """As tall as the text needs. Its height is known only after it was laid out."""
        for text in self.choice.findChildren(QLabel):
            if text.isVisible() and text.wordWrap():
                text.setMinimumHeight(max(0, text.heightForWidth(text.width())))
        self.adjustSize()

    def show_place(self) -> None:
        home = os.path.expanduser("~")
        shown = "~" + self.place[len(home) :] if self.place.startswith(home + os.sep) else self.place
        self.where.setText(self.fontMetrics().elidedText(shown or "a folder you choose", Qt.TextElideMode.ElideMiddle, 250))
        self.where.setToolTip(self.place)

    def change_place(self) -> bool:
        if chosen := QFileDialog.getExistingDirectory(self, "Where should it go?", self.place):
            self.place = chosen
            QSettings().setValue("save_to", chosen)
            self.show_place()
            self.error.hide()
        return bool(chosen)

    def say_format(self, *_) -> None:
        self.format_text.setText(FORMATS[self.format.currentData()].text)
        self.axes_text.setText(ORIENTATIONS[self.axes.currentData()].text)

    def start(self) -> None:
        """The place is in sight, so nobody is asked for it again."""
        if os.path.isdir(self.place) or self.change_place():
            self.save_to(self.place)

    def save_to(self, parent: str) -> None:
        kind = self.kinds.checkedId()
        _, series, photos = self.scopes[self.scope.currentIndex()]
        what = (self.library, series, photos, parent)
        if kind == SPLIT:
            now = self.scope.currentIndex()
            recipe = self.recipes[now] if now < len(self.recipes) else None
            self.work = Work(save_split, *what, plan=self.ways[kind].plan(), pictures=self.pictures, recipe=recipe)
        elif kind == NNUNET:
            self.work = Work(save_nnunet, *what, images=self.used_images(), plan=self.ways[kind].plan())
        elif kind in (PRIVATE, VOLUMES):
            options = Options(
                research=kind == VOLUMES or self.research.isChecked(), hide_faces=self.faces.isChecked(), facts=tuple(self.added())
            )
            if kind == VOLUMES:
                QSettings().setValue("volume_format", self.format.currentData())
                how = {"ending": self.format.currentData(), "orientation": self.axes.currentData()}
                self.work = Work(save_volumes, *what, options=options, **how)
            else:
                self.work = Work(save_without_details, *what, options=options)
        else:
            self.work = Work(save_sorted if kind == SORTED else save_table, *what)
        self.work.progress.connect(self.show_progress)
        self.work.done.connect(self.show_result)
        self.work.failed.connect(self.show_error)
        self.error.hide()
        self.show_progress(0, 0)
        self.pages.setCurrentIndex(1)
        self.work.start()

    # ---- second page: progress

    def build_progress(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(12)
        layout.addStretch()
        self.saying = label("", "heading")
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        layout.addWidget(self.saying)
        layout.addWidget(self.bar)
        layout.addWidget(button("Stop", action=self.stop), 0, Qt.AlignmentFlag.AlignLeft)
        layout.addStretch()
        return page

    def stop(self) -> None:
        if self.work:
            self.work.end()

    def show_progress(self, done: int, total: int) -> None:
        self.bar.setRange(0, total)
        self.bar.setValue(done)
        self.saying.setText(f"{KINDS[self.kinds.checkedId()].doing} {done:,} of {total:,}" if total else "Preparing")

    def show_error(self, text: str) -> None:
        self.error.setText(text)
        self.error.show()
        self.pages.setCurrentIndex(0)

    # ---- third page: the result

    def build_result(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)
        self.headline = label("", "title")
        self.summary = label()
        self.parts = QVBoxLayout()  # of a split
        self.careful = QVBoxLayout()  # what can spoil the work
        self.careful.setSpacing(8)
        self.reasons = label()
        self.reasons.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.reasons.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.details = QScrollArea()
        self.details.setWidgetResizable(True)
        self.details.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.details.setWidget(self.reasons)
        self.details.viewport().setAutoFillBackground(False)
        self.show_more = button("Show details", "link", self.toggle_details)
        self.advice = label("", "quiet")
        self.show_held = button("List of these files", "link", self.open_held)
        self.show_links = button("Show the code list", "link", lambda: open_path(self.outcome.link_table if self.outcome else None))
        self.look = button("Look through the copy", "main", self.look_through)
        self.close_ = button("Done", action=self.accept)
        left = Qt.AlignmentFlag.AlignLeft
        layout.addWidget(self.headline)
        layout.addWidget(self.summary)
        layout.addLayout(self.parts)
        layout.addLayout(self.careful)
        layout.addWidget(self.show_more, 0, left)
        layout.addWidget(self.details, 1)
        layout.addWidget(self.show_held, 0, left)
        layout.addWidget(self.advice)
        layout.addWidget(self.show_links, 0, left)
        layout.addStretch()
        row = QHBoxLayout()
        row.addWidget(
            button(
                "Show in folder", "" if self.offered == COPIES else "main", lambda: open_path(self.outcome.folder if self.outcome else None)
            )
        )
        row.addStretch()
        row.addWidget(self.close_)
        row.addWidget(self.look)
        layout.addLayout(row)
        return page

    def show_result(self, result: Result) -> None:
        self.outcome = result
        kind = self.kinds.checkedId()
        done = "Split saved" if result.counts else "Ready for nnU-Net" if kind == NNUNET else "Saved"
        self.headline.setText("Stopped" if result.stopped else done if result.saved else "Nothing was saved")
        text, lines = f"{plural(result.saved, 'file')} in “{result.folder.name}”.", list(result.changed)
        if kind == SORTED and result.saved:
            text += " Each one was compared with the original."
        if result.left_out:
            text += f" {plural(len(result.left_out), 'exact copy was', 'exact copies were')} left out."
        for files, one, many in (
            (result.held_back, "file was held back", "files were held back"),
            (result.failed, "file could not be saved", "files could not be saved"),
        ):
            if files:
                lines.append(f"{plural(len(files), one, many)}:")
                lines += [f"  {reason}" for reason in dict.fromkeys(reason for _, reason in files)][:4]
        if result.counts:
            text, lines = f"Lists of files in “{result.folder.name}”. The scans themselves stay where they are.", result.notes
            self.show_parts(result)
        self.summary.setText(text)
        self.show_careful(result.warnings)
        rest = [line for line in lines if line not in result.warnings]
        self.reasons.setText(("\n\n" if result.counts else "\n").join(rest))
        self.show_more.setVisible(bool(rest) and bool(result.counts))
        self.details.setVisible(bool(rest) and not result.counts)  # of a split, the parts and the warnings come first
        self.show_held.setVisible(bool(result.held_back or result.failed))
        self.advice.setText(
            "Before you share it, look through the images yourself: no program finds every name and every face. "
            "The list that links codes to patients stays on this computer."
        )
        self.advice.setVisible(kind in (PRIVATE, VOLUMES))
        self.show_links.setVisible(result.link_table is not None)
        seen = kind == PRIVATE or (kind == VOLUMES and self.format.currentData() != ".npz")
        self.look.setVisible(seen and result.saved > 0)
        self.pages.setCurrentIndex(2)

    def show_parts(self, result: Result) -> None:
        empty(self.parts)
        everyone = sum(groups for groups, _ in result.counts.values())
        unit = "patient" if self.library.patient_count else "group"
        what = "photo" if self.pictures else "scan"
        for name, (groups, count) in result.counts.items():
            title = {"train": "Training"}.get(name, name.capitalize()) + (f", {result.names[name]}" if name in result.names else "")
            self.parts.addWidget(Bar(title, groups, everyone, f"{plural(groups, unit)}, {plural(count, what)}"))

    def show_careful(self, warnings: list[str]) -> None:
        empty(self.careful)
        if warnings:
            self.careful.addWidget(label("Read this before you train", "heading"))
        for text in warnings:
            line = QWidget()
            row = QHBoxLayout(line)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            row.addWidget(Sign("note"), 0, Qt.AlignmentFlag.AlignTop)
            row.addWidget(label(text), 1)
            self.careful.addWidget(line)

    def toggle_details(self) -> None:
        on = not self.details.isVisible()
        self.details.setVisible(on)
        self.show_more.setText("Hide details" if on else "Show details")
        self.resize(self.width(), max(self.height(), 640) if on else self.minimumSizeHint().height())

    def look_through(self) -> None:
        if self.outcome:
            self.accept()
            self.look_at.emit(str(self.outcome.folder))

    def open_held(self) -> None:
        """Contains original paths, so it is stored with the private data and not in the copy."""
        from scantidy.read.cache import cache_folder

        if self.outcome:
            path = cache_folder() / "held back.csv"
            held_back_table(self.outcome, path)
            open_path(path)

    def reject(self) -> None:
        if self.work and self.work.isRunning():
            self.work.end()  # Escape during saving means Stop, never a half-hidden task
        else:
            super().reject()


class Choice(QFrame):
    """One kind of copy. The whole card can be clicked."""

    def __init__(self, kind: Kind) -> None:
        super().__init__()
        self.setObjectName("choice")
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self.inside = QVBoxLayout(self)
        self.inside.setContentsMargins(14, 9, 14, 10)
        self.inside.setSpacing(2)
        self.radio = QRadioButton(kind.title)
        self.radio.setProperty("role", "choice")
        self.radio.setAccessibleDescription(kind.text)
        self.inside.addWidget(self.radio)
        explained = label(kind.text, "quiet")
        explained.setContentsMargins(26, 0, 0, 0)
        self.inside.addWidget(explained)

    def mousePressEvent(self, event) -> None:
        self.radio.setChecked(True)

    def mark(self, on: bool) -> None:
        self.setProperty("on", on)
        self.style().unpolish(self)
        self.style().polish(self)


def open_path(path: Path | None) -> None:
    if path:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
