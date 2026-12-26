"""The main window: choose a folder, see what is in it, save a copy."""

from __future__ import annotations

import os
import sys

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from PySide6.QtCore import QRectF, QSettings, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFontMetrics, QIcon, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)  # fmt: skip

from scantidy.check.advice import UNREADABLE as ABOUT_UNREADABLE
from scantidy.check.advice import advice
from scantidy.check.library import brief, verdict
from scantidy.decisions import PATIENT, all_files, kept, say_skipped
from scantidy.drives import removable_drives
from scantidy.gui import theme
from scantidy.gui.basics import Keys, MenuButton, Sign, button, empty, label
from scantidy.gui.compare import CompareDialog
from scantidy.gui.details import Details
from scantidy.gui.lists import PeopleTable, PhotoList, SeriesTable
from scantidy.gui.overview import Grid, Overview
from scantidy.gui.report import Report
from scantidy.gui.save import COPIES, TRAINING, SaveDialog, Scope
from scantidy.gui.settings import SettingsRow
from scantidy.gui.sidebar import OVERVIEW, PHOTOS, UNREADABLE, Filter, Sidebar
from scantidy.gui.work import Work
from scantidy.learn.odd import can_look_closer, look_closer
from scantidy.model import PROBLEM, Finding, Library, Photo, Series, matches, plural
from scantidy.people import is_dataset
from scantidy.read.cache import Cache
from scantidy.recipe import write_recipe
from scantidy.scan import scan
from scantidy.settings import SETTINGS, Choice

PEOPLE, SCANS_, PICTURES = "Patients", "Scans", "Pictures"


class Film(QFrame):
    """The place to drop a folder: a dark film, with the slices of a scan. One is missing, which is what this program looks for."""

    def __init__(self) -> None:
        super().__init__()
        self.over = False

    def paintEvent(self, event) -> None:
        t, painter = theme.current(), QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        painter.setBrush(QColor(t.film))
        painter.setPen(
            QPen(
                QColor("#7fc4dd" if self.over else "#33454f"),
                3 if self.over else 1.5,
                Qt.PenStyle.SolidLine if self.over else Qt.PenStyle.DashLine,
            )
        )
        painter.drawRoundedRect(area, 12, 12)
        painter.setPen(Qt.PenStyle.NoPen)
        slices, missing, wide = 48, (30, 31), 420.0
        step, left, top = wide / slices, (self.width() - wide) / 2, 44.0
        for n in range(slices):
            tall = 34 * (0.35 + 0.65 * (1 - (2 * (n + 0.5) / slices - 1) ** 2) ** 0.5)  # a head from chin to crown
            if n in missing:
                painter.setBrush(QColor("#ff806c"))
                painter.drawRect(QRectF(left + n * step, top + 20, step, 3))
            else:
                painter.setBrush(QColor("#6aa5bd"))
                painter.drawRect(QRectF(left + n * step, top + 20 - tall / 2, step - 2, tall))


class Start(QWidget):
    chosen = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setAcceptDrops(True)
        centre = Qt.AlignmentFlag.AlignCenter
        self.drop = Film()
        self.drop.setFixedWidth(720)
        inside = QVBoxLayout(self.drop)
        inside.setContentsMargins(60, 112, 60, 40)
        inside.setSpacing(10)
        title = label("Drop a folder of scans here", "onfilm")
        title.setAlignment(centre)
        text = label("You see at once what is in it, what is wrong with it, and what to do about that.", "onfilm-quiet")
        text.setAlignment(centre)
        self.error = label("", "onfilm-quiet")
        self.error.setAlignment(centre)
        self.error.setStyleSheet("color: #ff9d8c;")
        self.error.hide()
        inside.addWidget(title)
        inside.addWidget(text)
        inside.addSpacing(12)
        inside.addWidget(button("Choose a folder", "main", self.choose), 0, centre)
        inside.addWidget(self.error)
        facts = QHBoxLayout()
        facts.setSpacing(24)
        for head, said in (
            ("Reads", "DICOM, NIfTI, NRRD, segmentations, microscope slides and photos"),
            ("Finds", "missing slices, mixed-up patients, outlines in the wrong place, copies"),
            ("Saves", "clean copies, honest splits and folders for nnU-Net"),
        ):
            one = QVBoxLayout()
            one.setSpacing(2)
            one.addWidget(label(head, "strong"))
            text_below = label(said, "quiet")
            text_below.setFixedWidth(224)
            text_below.setMinimumHeight(text_below.fontMetrics().boundingRect(0, 0, 224, 400, Qt.TextFlag.TextWordWrap, said).height() + 4)
            one.addWidget(text_below)
            one.addStretch()
            facts.addLayout(one, 1)
        promise = label("Your files are never changed, and nothing leaves this computer.", "quiet")
        self.places = QVBoxLayout()
        self.places.setSpacing(2)
        self.places.setContentsMargins(0, 0, 0, 0)
        holder = QWidget()
        holder.setFixedWidth(720)
        below = QVBoxLayout(holder)
        below.setContentsMargins(0, 8, 0, 0)
        below.setSpacing(16)
        below.addLayout(facts)
        below.addWidget(promise)
        below.addLayout(self.places)
        layout = QVBoxLayout(self)
        layout.addStretch(2)
        layout.addWidget(self.drop, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(holder, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch(3)
        self.shown: list = []
        self.timer = QTimer(self, interval=2000)
        self.timer.timeout.connect(self.refresh)
        self.refresh()

    def showEvent(self, event) -> None:
        self.refresh()
        self.timer.start()

    def hideEvent(self, event) -> None:
        self.timer.stop()

    def refresh(self) -> None:
        """Plugged-in drives and recent folders, each one click away."""
        drives = [(f"Drive “{name}”", path) for name, path in removable_drives()]
        recent = [(os.path.basename(path) or path, path) for path in recent_folders() if os.path.isdir(path)]
        places = drives + [p for p in recent if p[1] not in {d[1] for d in drives}]
        if places == self.shown:
            return
        self.shown = places
        empty(self.places)
        if places:
            self.places.addWidget(label("Open again", "strong"))
        for text, path in places[:6]:
            self.places.addWidget(Place(text, path, partial(self.chosen.emit, path)))
        if recent:
            forget = button("Forget these folders", "link", self.forget)
            forget.setToolTip("Deletes everything scantidy remembers about them. The folders themselves stay as they are.")
            self.places.addWidget(forget, 0, Qt.AlignmentFlag.AlignLeft)

    def forget(self) -> None:
        decided = all_files()
        if decided and not self.sure(len(decided)):
            return
        for path in recent_folders():
            Cache(path).forget()
        for file in decided:
            file.unlink(missing_ok=True)
        QSettings().setValue("recent", [])
        self.refresh()

    def sure(self, count: int) -> bool:
        """Decisions are work that nobody can read from the folder again."""
        text = f"This also deletes what you decided to keep or skip in {plural(count, 'folder')}. It cannot be brought back."
        return QMessageBox.question(self, "Forget these folders", text) == QMessageBox.StandardButton.Yes

    def choose(self) -> None:
        if path := QFileDialog.getExistingDirectory(self, "Choose a folder with scans or photos"):
            self.chosen.emit(path)

    def mark(self, over: bool) -> None:
        self.drop.over = over
        self.drop.update()

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.mark(True)

    def dragLeaveEvent(self, event) -> None:
        self.mark(False)

    def dropEvent(self, event) -> None:
        self.mark(False)
        path = event.mimeData().urls()[0].toLocalFile()
        self.chosen.emit(path if os.path.isdir(path) else os.path.dirname(path))


class Place(QWidget):
    """A folder that was open before: its name, and where it is."""

    def __init__(self, name: str, path: str, action: Callable) -> None:
        super().__init__()
        line = QHBoxLayout(self)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(12)
        self.name = button(name.replace("&", "&&"), "link", action)
        self.name.setToolTip(path)
        line.addWidget(self.name)
        where = label(QFontMetrics(QApplication.font()).elidedText(path, Qt.TextElideMode.ElideMiddle, 420), "quiet", wrap=False)
        line.addWidget(where)
        line.addStretch()


class Reading(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.text = label("", "title")
        self.text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedWidth(480)
        self.stop = QPushButton("Stop and show what was found")
        self.promise = label("The files are only read. What was read is remembered, so the next time is faster.", "quiet")
        self.promise.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout = QVBoxLayout(self)
        layout.setSpacing(18)
        layout.addStretch(2)
        layout.addWidget(self.text)
        layout.addWidget(self.bar, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self.promise)
        layout.addWidget(self.stop, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch(3)

    def show_progress(self, done: int, total: int) -> None:
        self.bar.setRange(0, total)
        self.bar.setValue(done)
        self.text.setText(f"Reading {done:,} of {total:,} files" if total else "Looking for files")


class Found(QWidget):
    """What was found: what to show on the left, the list in the middle, the picture on the right."""

    look_at = Signal(str)  # open another folder: the copy that was just saved
    other_folder = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.library = Library("")
        self.texts: dict[int, str] = {}
        self.filter: Filter | None = None
        self.summary = label("", wrap=False)
        self.folder = MenuButton("")
        self.folder.setProperty("role", "folder")
        self.folder.setMenu(QMenu(self.folder))
        self.folder.menu().aboutToShow.connect(self.fill_folder_menu)
        self.save = button("Save a copy", "main", lambda: self.open_save(COPIES))
        self.train = button("Prepare for training", action=lambda: self.open_save(TRAINING))
        self.train.setToolTip("Split into training and test, volumes, or a folder for nnU-Net")
        self.verdict = label("", "quiet", wrap=False)
        self.report = Report()
        self.report.show_me.connect(self.sidebar_choose)
        self.report.show_complete.connect(self.show_complete)
        self.report.look_closer.connect(self.look_closer)
        self.banner = Banner()
        self.below = Below([("↑↓", "next"), ("K", "keep"), ("X", "skip"), ("Enter", "large picture")])
        self.below.undo.clicked.connect(self.undo)
        self.before: list[tuple[str, dict]] = []  # decisions before each step, to go back
        self.closer = button("Look at the images too", "link", self.look_closer)
        self.closer.setToolTip(
            "Finds sequences with swapped names, images that are cut off, turned or damaged, and segmentations in the wrong place. "
            "Takes a few seconds for 100 scans."
        )
        self.looking: Work | None = None
        self.sidebar = Sidebar()
        self.sidebar.chosen.connect(self.show_filter)
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.wait = QTimer(self, singleShot=True, interval=120)
        self.wait.timeout.connect(self.update_list)
        self.search.textChanged.connect(self.wait.start)

        self.settings = SettingsRow()
        self.settings.changed.connect(self.update_list)
        self.details = Details()
        self.details.enlarged.connect(self.enlarge)
        self.settings.said.connect(self.search.setText)
        self.settings.skipped.connect(self.refresh_decisions)
        self.scans, self.people, self.photos = SeriesTable(), PeopleTable(), PhotoList()
        self.overview = Overview()
        self.mode = SCANS_
        self.tabs = {m: button(m, "tab", lambda m=m: self.show_as(m)) for m in (PEOPLE, SCANS_, PICTURES)}
        for tab in self.tabs.values():
            tab.setCheckable(True)
        self.people.selectionModel().currentChanged.connect(self.show_details)
        for view in (self.scans, self.people, self.overview.grid, self.photos):
            view.selectionModel().selectionChanged.connect(self.show_details)
            view.activated.connect(lambda *_: self.details.enlarge.setChecked(True))
        self.empty = label("", "quiet")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.clear_all = button("Clear search and filters", action=self.show_everything)
        self.nothing = QWidget()
        hollow = QVBoxLayout(self.nothing)
        hollow.setSpacing(14)
        hollow.addStretch(2)
        hollow.addWidget(self.empty)
        hollow.addWidget(self.clear_all, 0, Qt.AlignmentFlag.AlignCenter)
        hollow.addStretch(3)
        self.unreadable = QTextEdit(readOnly=True)
        self.lists = QStackedWidget()
        for page in (self.scans, self.people, self.overview, self.photos, self.nothing, self.unreadable):
            self.lists.addWidget(page)

        middle = QWidget()
        column = QVBoxLayout(middle)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        first = QHBoxLayout()
        first.setSpacing(0)
        self.photos_title = label("Photos", "heading", wrap=False)
        self.photos_title.setContentsMargins(0, 0, 18, 0)
        first.addWidget(self.photos_title)
        for tab in self.tabs.values():
            first.addWidget(tab)
        first.addWidget(self.search, 1)
        first.addSpacing(8)
        first.addWidget(self.settings.add)
        column.addLayout(first)
        column.addWidget(self.settings)
        column.addWidget(self.banner)
        column.addWidget(self.lists, 1)
        column.addWidget(self.below)
        self.middle = middle
        self.beside = QSplitter()
        self.split = QSplitter()
        self.content = QStackedWidget()
        self.content.addWidget(self.report)
        self.content.addWidget(self.beside)
        for splitter, parts, sizes in (
            (self.beside, ((middle, 3), (self.details, 2)), [744, 430]),
            (self.split, ((self.sidebar, 0), (self.content, 1)), [224, 1174]),
        ):
            splitter.setHandleWidth(12)
            splitter.setChildrenCollapsible(False)
            for number, (widget, stretch) in enumerate(parts):
                splitter.addWidget(widget)
                splitter.setStretchFactor(number, stretch)
            splitter.setSizes(sizes)

        top = QHBoxLayout()
        self.verdict.setMinimumHeight(self.closer.sizeHint().height())  # nothing moves when the link goes
        said = QVBoxLayout()
        said.setSpacing(0)
        second = QHBoxLayout()
        second.setSpacing(12)
        second.addWidget(self.verdict)
        second.addWidget(self.closer)
        second.addStretch()
        name = QHBoxLayout()
        name.setSpacing(14)
        name.addWidget(self.folder)
        name.addWidget(self.summary)
        name.addStretch()
        said.addLayout(name)
        self.told = QWidget()
        self.told.setLayout(second)
        second.setContentsMargins(0, 0, 0, 0)
        said.addWidget(self.told)
        top.addLayout(said)
        top.addStretch()
        top.addWidget(self.train)
        top.addWidget(self.save)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 16)
        layout.setSpacing(12)
        layout.addLayout(top)
        layout.addWidget(self.split, 1)
        for key, action in (("Ctrl+F", self.search.setFocus), ("Ctrl+S", self.save.click), ("Escape", self.leave), ("Ctrl+Z", self.undo)):
            QShortcut(QKeySequence(key), self, action)
        self.details.decide.decided.connect(self.decide)
        for key, skip in (("K", False), ("X", True)):
            QShortcut(QKeySequence(key), self, lambda skip=skip: self.decide_and_go_on(skip))

    def show_library(self, library: Library) -> None:
        self.stop_looking()
        self.library = library
        self.shown: list[Any] = []
        self.closer.setText("Look at the images too")
        self.texts = {id(s): text_of(s, library) for s in library.series} | {id(p): p.search_text() for p in library.photos}
        patients = library.patient_count
        parts = []
        if library.series:
            parts.append(plural(library.image_count, "image") + (f" of {plural(patients, 'patient')}" if patients else ""))
        if library.photos:
            parts.append(plural(len(library.photos), "photo"))
        name = os.path.basename(library.root) or library.root
        text = " and ".join(parts) or "Nothing found"
        self.folder.setText(name.replace("&", "&&"))
        self.folder.setToolTip(library.root)
        self.summary.setText(text + (". Stopped early: this is only a part." if library.stopped else ""))
        self.before = []
        self.below.say("")
        self.unreadable.setPlainText(
            "\n\n".join(f"{os.path.relpath(path, library.root)}\n{reason}" for path, reason in library.unreadable[:5000])
        )
        self.save.setEnabled(bool(library.series or library.photos))
        self.train.setEnabled(bool(library.series or library.photos))
        self.verdict.setText(verdict(library))
        self.closer.setVisible(can_look_closer(library))
        self.leave()
        self.search.blockSignals(True)
        self.search.clear()
        self.search.blockSignals(False)
        self.settings.show_library(library)
        self.details.library = library
        self.details.show_nothing("")  # nothing of the folder before stays in the picture
        self.scans.make_room(library)
        self.people.show_library(library)
        self.overview.show_library(library)
        self.mode = PEOPLE if is_dataset(library) else SCANS_
        self.sidebar.show_library(library)
        self.sidebar.setVisible(bool(library.series or library.photos or library.unreadable))
        first = self.sidebar.currentItem()
        self.show_filter(first.data(Qt.ItemDataRole.UserRole) if first else None)

    # ---- the list

    @property
    def view(self) -> SeriesTable | PeopleTable | Grid | PhotoList:
        if self.filter and self.filter.of == PHOTOS:
            return self.photos
        if self.mode == PICTURES:
            return self.overview.grid
        return self.people if self.mode == PEOPLE else self.scans

    def show_as(self, mode: str) -> None:
        self.mode = mode
        self.update_list()

    @property
    def on_report(self) -> bool:
        return self.filter is not None and self.filter.of == OVERVIEW

    def sidebar_choose(self, name: str) -> None:
        self.sidebar.choose(name)
        self.view.setFocus()

    def show_everything(self) -> None:
        self.search.clear()
        self.settings.reset()

    def show_complete(self, needs: list[str]) -> None:
        self.sidebar.choose("All patients")
        self.settings.choice.needs = set(needs)
        self.settings.refresh()
        self.settings.changed.emit()

    def items(self) -> list:
        return self.library.photos if self.view is self.photos else self.library.series

    def show_filter(self, chosen: Filter | None) -> None:
        self.filter = chosen
        photos = chosen is not None and chosen.of == PHOTOS
        self.search.setPlaceholderText("Search, e.g. canon may 2024" if photos else "Search, e.g. MR brain 2024")
        self.update_list()

    def update_list(self, row: int = 0, column: int = 0) -> None:
        self.content.setCurrentWidget(self.report if self.on_report else self.beside)
        self.told.setVisible(not self.on_report)  # the page says it all, and more
        self.summary.setVisible(not self.on_report)
        if self.on_report:
            self.shown = self.items()
            self.report.show_library(self.library, self.closer.isVisibleTo(self.told))
            return
        self.banner.explain(self.filter)
        self.details.setVisible(self.filter is None or self.filter.of != UNREADABLE)
        self.photos_title.setVisible(self.filter is not None and self.filter.of == PHOTOS)
        self.below.setVisible(self.filter is None or self.filter.of != UNREADABLE)
        if self.filter and self.filter.of == UNREADABLE:
            self.search.hide()
            self.settings.hide()
            self.settings.add.hide()
            for tab in self.tabs.values():
                tab.hide()
            self.lists.setCurrentWidget(self.unreadable)
            self.details.show_nothing("")
            return
        self.search.show()
        query, view = self.search.text(), self.view
        if isinstance(view, (SeriesTable, PeopleTable)):
            view.focus_on(self.filter.code if self.filter else "")
        scans = view is not self.photos
        for mode, tab in self.tabs.items():
            tab.setVisible(scans and (mode != PICTURES or self.overview.kinds.count() > 0))
            tab.setChecked(mode == self.mode)
        rows = [i for i in self.items() if (not self.filter or self.filter.keeps(i)) and matches(self.texts[id(i)], query)]
        if scans:
            rows = self.settings.pick(rows)
            self.settings.words = query.strip()
            self.settings.count(rows, searched=bool(query.strip()) or bool(self.library.decisions))
        self.shown = rows
        self.settings.setVisible(
            scans
            and (
                bool(self.settings.choice)
                or bool(query.strip())
                or bool(self.library.decisions)
                or self.settings.told.isVisibleTo(self.settings)
            )
        )
        self.settings.add.setVisible(scans)
        view.rows.show(rows)
        if isinstance(view, (SeriesTable, PeopleTable)) and view.horizontalHeader().sortIndicatorSection() >= 0:
            view.rows.sort(view.horizontalHeader().sortIndicatorSection(), view.horizontalHeader().sortIndicatorOrder())
        self.details.setVisible(bool(view.rows.rows))  # no black hole beside an empty list
        if view.rows.rows:
            self.lists.setCurrentWidget(self.overview if view is self.overview.grid else view)
            view.setCurrentIndex(view.rows.index(min(row, len(view.rows.rows) - 1), column))
            return
        self.empty.setText(
            f"These patients have no {self.overview.grid.rows.kind} that can be shown."
            if rows
            else "Nothing matches."
            if self.items()
            else "There are no scans or photos in this folder.\nChoose another one with “Other folder”."
        )
        self.clear_all.setVisible(bool(self.items()) and (bool(query.strip()) or bool(self.settings.choice)))
        self.below.hide()
        self.lists.setCurrentWidget(self.nothing)
        self.details.show_nothing("")

    def show_details(self, *_) -> None:
        view = self.view
        if isinstance(view, PeopleTable):
            if series := view.shown_series():
                self.details.show_series(series)
                self.show_decision()
            return
        index = view.currentIndex()
        if index.isValid() and index.row() < len(view.rows.rows):
            item = view.rows.rows[index.row()]
            self.details.show_photo(item) if isinstance(item, Photo) else self.details.show_series(item)
            self.show_decision()

    # ---- keep or skip

    def show_decision(self) -> None:
        """What was decided about the item in the picture, or what a decision would be about."""
        item, decisions = self.details.item, self.library.decisions
        self.details.decide.setVisible(item is not None and decisions is not None)
        if item is None or decisions is None:
            return
        made = decisions.of(self.library, item)
        what, name = (made.what, made.id) if made else decisions.subject(self.library, item, self.mode != SCANS_)
        same = [i for i in self.items() if self.library.person(i) == name] if what == PATIENT else [item]
        found = sorted((f for i in same for f in i.findings), key=lambda f: f.level != PROBLEM)
        self.details.decide.show_decision(made, what, brief(found[0]) if found else "")

    def decide(self, skip: bool | None, because: str, go_on: bool = False) -> None:
        """About the item in the picture, or about all rows if several are selected."""
        item, decisions, view = self.details.item, self.library.decisions, self.view
        if item is None or decisions is None or self.on_report:
            return
        row, column = view.currentIndex().row(), view.currentIndex().column()
        several = len({i.row() for i in view.selectionModel().selectedIndexes()}) > 1
        subjects = {}
        for one in view.chosen() if several else [item]:
            made = decisions.of(self.library, one)
            what = (made.what, made.id) if made else decisions.subject(self.library, one, self.mode != SCANS_)
            subjects[what[0], what[1].casefold()] = what
        names = [name.rsplit("/", 1)[-1] for _, name in subjects.values()]
        done = "undecided again" if skip is None else "skipped" if skip else "kept"
        said = f"{names[0] if len(names) == 1 else f'{len(names)} rows'} {done}"
        self.before.append((said, dict(decisions.made)))
        for subject in subjects.values():
            decisions.decide(subject, skip, because)
        self.below.say(said)
        if not self.refresh_decisions():
            self.show_filter(self.filter)  # the last one of its kind was decided
            return
        listed = {id(i) for i in self.items() if not self.filter or self.filter.keeps(i)}
        self.update_list(row + (go_on and id(item) in listed), column)

    def undo(self) -> None:
        """Back to before the last decision, and to the row it was about."""
        if not self.before:
            return
        said, made = self.before.pop()
        row, column = self.view.currentIndex().row(), self.view.currentIndex().column()
        self.library.decisions.made = made
        self.library.decisions.save()
        self.refresh_decisions()
        self.update_list(max(0, row), max(0, column))
        self.below.say(f"Taken back: {said}" if not self.before else "", undo=bool(self.before))

    def refresh_decisions(self) -> bool:
        """Everything around the list. False if what the list showed is not in the sidebar any more."""
        self.verdict.setText(verdict(self.library))
        self.people.show_remarks()
        self.scans.make_room(self.library)
        before = self.filter.text if self.filter else ""
        self.sidebar.show_library(self.library, stay=before)
        chosen = self.sidebar.currentItem()
        self.filter = chosen.data(Qt.ItemDataRole.UserRole) if chosen else None
        return self.filter is None or self.filter.text == before

    def decide_and_go_on(self, skip: bool) -> None:
        if self.details.item is not None and self.lists.currentWidget() is not self.unreadable:
            self.decide(skip, self.details.decide.reason if skip else "", go_on=True)

    # ---- the picture in the whole window

    def enlarge(self, on: bool) -> None:
        self.sidebar.setVisible(not on)
        self.middle.setVisible(not on)
        if on:
            self.details.strip.setFocus()  # the arrow keys then move through the slices
        else:
            self.view.setFocus()

    def leave(self) -> None:
        self.details.enlarge.setChecked(False)

    # ---- saving

    def scopes(self) -> list[Scope]:
        library, shown, chosen = self.library, list[Any](self.shown), list[Any](self.view.chosen())
        rows = len({i.row() for i in self.view.selectionModel().selectedIndexes()})  # the first row is always selected, which means nothing
        photos = self.view is self.photos
        what = ("photo", "photos") if photos else ("scan", "scans")
        all_series, all_photos = kept(library, library.series), kept(library, library.photos)  # what was skipped is never saved
        both = [plural(len(all_series), "scan")] if library.series else []
        both += [plural(len(all_photos), "photo")] if library.photos else []
        left = say_skipped(library, library.items)
        after = f" ({left})" if left else ""
        found: list[Scope] = [(f"Everything: {' and '.join(both)}{after}", all_series, all_photos)]
        parts = [("What the list shows", shown)] if shown and len(shown) < len(self.items()) else []
        if rows > 1 and len(chosen) < len(shown):
            parts.append(("Selected", chosen))
        for name, everything in parts:
            items = kept(library, everything)
            found.append((f"{name}: {plural(len(items), *what)}", [] if photos else items, items if photos else []))
        return found

    def recipes(self, scopes: list[Scope]) -> list[dict[str, Any] | None]:
        """For each scope the recipe that finds the same again. Rows selected by hand have none, and neither has a kind of problem."""
        found: list[dict[str, Any] | None] = [write_recipe(self.library, Choice())]
        by_kind = self.filter is not None and not all(self.filter.keeps(i) for i in self.items())
        for name, _, _ in scopes[1:]:
            again = name.startswith("What the list shows") and not by_kind and self.view is not self.photos
            found.append(self.settings.as_recipe() if again else None)
        return found

    def fill_folder_menu(self) -> None:
        menu = self.folder.menu()
        menu.clear()
        menu.addAction("Open another folder", self.other_folder.emit)
        for path in recent_folders():
            if path != self.library.root and os.path.isdir(path):
                menu.addAction(f"Open “{os.path.basename(path) or path}”".replace("&", "&&"), partial(self.look_at.emit, path))
        menu.addSeparator()
        together = menu.addAction("Compare with another folder", self.compare)
        together.setEnabled(bool(self.library.items))
        menu.addAction("Show it in the file manager", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self.library.root)))

    def compare(self) -> None:
        if folder := QFileDialog.getExistingDirectory(self, "Compare with which folder?"):
            CompareDialog(self.library, folder, self).exec()

    def open_save(self, offered: tuple[int, ...]) -> None:
        if self.save.isEnabled():
            scopes = self.scopes()
            dialog = SaveDialog(self.library, scopes, self, self.view is self.photos, offered, self.recipes(scopes), self.settings.split)
            dialog.look_at.connect(self.look_at)
            dialog.exec()

    # ---- what only the images show

    def look_closer(self) -> None:
        if self.looking and self.looking.isRunning():
            self.looking.end()
            return
        self.looking = Work(look_closer, self.library)
        self.looking.progress.connect(lambda done, total: self.closer.setText(f"Looking at {done:,} of {total:,}. Stop"))
        self.looking.done.connect(self.show_odd)
        self.looking.failed.connect(self.verdict.setText)
        self.closer.setText("Looking at the images. Stop")
        self.looking.start()

    def show_odd(self, found: list[tuple[Series, Finding]]) -> None:
        self.closer.setText("Look at the images too")
        if self.looking and self.looking.stopping:
            return
        for series, finding in found:
            series.findings.append(finding)
        self.closer.hide()
        self.texts |= {id(s): text_of(s, self.library) for s, _ in found}
        said = f"{plural(len(found), 'image looks', 'images look')} odd" if found else "Nothing odd in the images"
        self.verdict.setText(f"{verdict(self.library)} {said}.")
        self.scans.make_room(self.library)
        self.people.show_library(self.library)
        self.sidebar.show_library(self.library)
        first = self.sidebar.currentItem()
        self.show_filter(first.data(Qt.ItemDataRole.UserRole) if first else None)

    def stop_looking(self) -> None:
        if self.looking and self.looking.isRunning():
            self.looking.done.disconnect()
            self.looking.end()
            self.looking.wait(5000)


class Banner(QFrame):
    """What the chosen kind of finding means, and what to do about it."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("banner")
        self.sign = Sign("note", 22)
        self.title, self.why, self.do = label("", "heading"), label(), label("", "quiet")
        texts = QVBoxLayout()
        texts.setSpacing(3)
        for text in (self.title, self.why, self.do):
            texts.addWidget(text)
        line = QHBoxLayout(self)
        line.setContentsMargins(14, 11, 14, 12)
        line.setSpacing(10)
        line.addWidget(self.sign, 0, Qt.AlignmentFlag.AlignTop)
        line.addLayout(texts, 1)
        self.hide()

    def explain(self, chosen: Filter | None) -> None:
        self.setVisible(chosen is not None and bool(chosen.level))
        if chosen and chosen.level:
            why, do = ABOUT_UNREADABLE if chosen.of == UNREADABLE else advice(chosen.code)
            self.sign.level = chosen.level
            self.sign.update()
            self.title.setText(chosen.text)
            self.why.setText(why)
            self.do.setText(do)


class Below(QWidget):
    """Under the list: which keys work here; after a decision, what was done and the way back."""

    def __init__(self, keys: list[tuple[str, str]]) -> None:
        super().__init__()
        self.keys = Keys(keys)
        self.said = label("", wrap=False)
        self.undo = button("Undo", "link")
        self.undo.setToolTip("Ctrl+Z")
        line = QHBoxLayout(self)
        line.setContentsMargins(2, 0, 2, 0)
        line.setSpacing(12)
        line.addWidget(self.said)
        line.addWidget(self.undo)
        line.addWidget(self.keys, 1)
        self.say("")

    def say(self, text: str, undo: bool = True) -> None:
        self.said.setText(text)
        self.said.setVisible(bool(text))
        self.undo.setVisible(bool(text) and undo)


def text_of(series: Series, library: Library) -> str:
    """What the search looks through. "120kv b30" and the other ID of the patient are found as well."""
    settings = [value for s in SETTINGS if (value := s.of(series))]
    return " ".join([series.search_text(), library.person(series), *settings, *(v.replace(" ", "") for v in settings)]).casefold()


class Window(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("scantidy")
        self.resize(1440, 860)
        self.setMinimumSize(1040, 620)
        self.start, self.reading, self.found = Start(), Reading(), Found()
        self.pages = QStackedWidget()
        for page in (self.start, self.reading, self.found):
            self.pages.addWidget(page)
        self.setCentralWidget(self.pages)
        self.work: Work | None = None
        self.start.chosen.connect(self.open_folder)
        self.reading.stop.clicked.connect(self.stop)
        self.found.look_at.connect(self.open_folder)
        self.found.other_folder.connect(lambda: self.pages.setCurrentWidget(self.start))
        QShortcut(QKeySequence(QKeySequence.StandardKey.Open), self, self.start.choose)

    def stop(self) -> None:
        if self.work:
            self.work.end()

    def open_folder(self, path: str) -> None:
        if self.work and self.work.isRunning():
            return
        self.start.error.hide()
        self.reading.show_progress(0, 0)
        self.pages.setCurrentWidget(self.reading)
        self.work = Work(scan, path)
        self.work.progress.connect(self.reading.show_progress)
        self.work.done.connect(self.show_library)
        self.work.failed.connect(self.show_error)
        self.work.start()

    def show_library(self, library: Library) -> None:
        remember_folder(library.root)
        self.found.show_library(library)
        self.pages.setCurrentWidget(self.found)
        self.found.view.setFocus()

    def show_error(self, text: str) -> None:
        self.start.error.setText(text)
        self.start.error.show()
        self.pages.setCurrentWidget(self.start)

    def closeEvent(self, event) -> None:
        if self.work:
            self.work.end()
            self.work.wait(5000)
        self.found.stop_looking()
        self.found.details.close_loaders()
        self.found.photos.rows.thumbnails.close()
        self.found.overview.grid.rows.pictures.close()


def recent_folders() -> list[str]:
    value = QSettings().value("recent", [])
    return [value] if isinstance(value, str) else [str(v) for v in value] if isinstance(value, list) else []


def remember_folder(path: str) -> None:
    folders = [path, *(p for p in recent_folders() if p != path)]
    for old in folders[5:]:
        Cache(old).forget()  # patient data of folders no longer listed does not stay behind
    QSettings().setValue("recent", folders[:5])


def run(folder: str = "") -> int:
    running = QApplication.instance()
    app = running if isinstance(running, QApplication) else QApplication(sys.argv[:1])
    app.setApplicationName("scantidy")
    app.setOrganizationName("scantidy")
    if not (sys.platform == "darwin" and hasattr(sys, "frozen")):  # the Mac app brings its own, with the margin a Mac wants
        icon = QIcon(str(Path(__file__).with_name("logo.png")))
        icon.addFile(str(Path(__file__).with_name("logo-small.png")))
        app.setWindowIcon(icon)
    app.setStyle("Fusion")  # the same look and behaviour on every system
    theme.apply(app)
    app.styleHints().colorSchemeChanged.connect(lambda *_: theme.apply(app))
    window = Window()
    window.show()
    if folder:
        window.open_folder(folder)
    return app.exec()
