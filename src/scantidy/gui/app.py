"""The main window: choose a folder, see what is in it, save a copy."""

from __future__ import annotations

import os
import sys

from typing import Any

from PySide6.QtCore import QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)  # fmt: skip

from scantidy.drives import removable_drives
from scantidy.gui import theme
from scantidy.gui.basics import button, empty, label
from scantidy.gui.compare import CompareDialog
from scantidy.gui.details import Details
from scantidy.gui.lists import PhotoList, SeriesTable
from scantidy.gui.save import SaveDialog, Scope
from scantidy.gui.settings import SettingsRow
from scantidy.gui.sidebar import PHOTOS, UNREADABLE, Filter, Sidebar
from scantidy.gui.work import Work
from scantidy.model import Library, Photo, Series, matches, plural
from scantidy.read.cache import Cache
from scantidy.scan import scan
from scantidy.settings import SETTINGS


class Start(QWidget):
    chosen = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setAcceptDrops(True)
        self.drop = QFrame()
        self.drop.setObjectName("drop")
        self.drop.setFixedWidth(560)
        inside = QVBoxLayout(self.drop)
        inside.setContentsMargins(40, 44, 40, 40)
        inside.setSpacing(12)
        centre = Qt.AlignmentFlag.AlignCenter
        title = label("Drop a folder here", "title")
        title.setAlignment(centre)
        text = label(
            "Scans, segmentations, microscope slides and photos in it are found and checked. The folder itself is never changed.",
            "quiet",
        )
        text.setAlignment(centre)
        choose = button("Choose a folder", "main", self.choose)
        self.error = label("", "problem")
        self.error.setAlignment(centre)
        self.error.hide()
        inside.addWidget(title)
        inside.addWidget(text)
        inside.addSpacing(8)
        inside.addWidget(choose, 0, centre)
        inside.addWidget(self.error)
        self.places = QVBoxLayout()
        self.places.setSpacing(6)
        holder = QWidget()
        holder.setFixedWidth(560)
        holder.setLayout(self.places)
        self.places.setContentsMargins(0, 6, 0, 0)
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
        drives = [(f"Open the drive “{name}”", path) for name, path in removable_drives()]
        recent = [(f"Open “{os.path.basename(path) or path}” again", path) for path in recent_folders() if os.path.isdir(path)]
        places = drives + [p for p in recent if p[1] not in {d[1] for d in drives}]
        if places == self.shown:
            return
        self.shown = places
        empty(self.places)
        for text, path in places[:6]:
            place = button(text, action=lambda p=path: self.chosen.emit(p))
            place.setToolTip(path)
            self.places.addWidget(place)
        if recent:
            forget = button("Forget these folders", "link", self.forget)
            forget.setToolTip("Deletes everything scantidy remembers about them. The folders themselves stay as they are.")
            self.places.addWidget(forget, 0, Qt.AlignmentFlag.AlignHCenter)

    def forget(self) -> None:
        for path in recent_folders():
            Cache(path).forget()
        QSettings().setValue("recent", [])
        self.refresh()

    def choose(self) -> None:
        if path := QFileDialog.getExistingDirectory(self, "Choose a folder with scans or photos"):
            self.chosen.emit(path)

    def mark(self, over: bool) -> None:
        self.drop.setProperty("over", over)
        self.drop.style().unpolish(self.drop)
        self.drop.style().polish(self.drop)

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


class Reading(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.text = label("", "title")
        self.text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedWidth(480)
        self.stop = QPushButton("Stop and show what was found")
        layout = QVBoxLayout(self)
        layout.setSpacing(18)
        layout.addStretch(2)
        layout.addWidget(self.text)
        layout.addWidget(self.bar, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self.stop, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch(3)

    def show_progress(self, done: int, total: int) -> None:
        self.bar.setRange(0, total)
        self.bar.setValue(done)
        self.text.setText(f"Reading {done:,} of {total:,} files" if total else "Looking for files")


class Found(QWidget):
    """What was found: what to show on the left, the list in the middle, the picture on the right."""

    look_at = Signal(str)  # open another folder: the copy that was just saved

    def __init__(self) -> None:
        super().__init__()
        self.library = Library("")
        self.texts: dict[int, str] = {}
        self.filter: Filter | None = None
        self.summary = label("", wrap=False)
        self.back = button("Other folder")
        self.other = button("Compare", action=self.compare)
        self.other.setToolTip("Find patients and images that are also in another folder, for example in the test set")
        self.save = button("Save a copy", "main", self.open_save)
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
        self.scans, self.photos = SeriesTable(), PhotoList()
        for view in (self.scans, self.photos):
            view.selectionModel().selectionChanged.connect(self.show_details)
            view.activated.connect(lambda *_: self.details.enlarge.setChecked(True))
        self.empty = label("", "quiet")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.unreadable = QTextEdit(readOnly=True)
        self.lists = QStackedWidget()
        for page in (self.scans, self.photos, self.empty, self.unreadable):
            self.lists.addWidget(page)

        middle = QWidget()
        column = QVBoxLayout(middle)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        column.addWidget(self.search)
        column.addWidget(self.settings)
        column.addWidget(self.lists, 1)
        self.middle = middle
        self.split = QSplitter()
        self.split.setHandleWidth(10)
        self.split.setChildrenCollapsible(False)
        for number, (widget, stretch) in enumerate(((self.sidebar, 0), (middle, 3), (self.details, 2))):
            self.split.addWidget(widget)
            self.split.setStretchFactor(number, stretch)
        self.split.setSizes([236, 770, 404])

        top = QHBoxLayout()
        top.addWidget(self.summary)
        top.addStretch()
        top.addWidget(self.back)
        top.addWidget(self.other)
        top.addWidget(self.save)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 16)
        layout.setSpacing(12)
        layout.addLayout(top)
        layout.addWidget(self.split, 1)
        for key, action in (("Ctrl+F", self.search.setFocus), ("Ctrl+S", self.open_save), ("Escape", self.leave)):
            QShortcut(QKeySequence(key), self, action)

    def show_library(self, library: Library) -> None:
        self.library = library
        self.texts = {id(s): text_of(s, library) for s in library.series} | {id(p): p.search_text() for p in library.photos}
        patients = library.patient_count
        parts = []
        if library.series:
            parts.append(plural(library.image_count, "image") + (f" of {plural(patients, 'patient')}" if patients else ""))
        if library.photos:
            parts.append(plural(len(library.photos), "photo"))
        name = os.path.basename(library.root) or library.root
        text = " and ".join(parts) or "Nothing found"
        self.summary.setText(f"{text} in “{name}”" + (". Stopped early: this is only a part." if library.stopped else ""))
        self.summary.setToolTip(library.root)
        self.unreadable.setPlainText("\n\n".join(f"{path}\n{reason}" for path, reason in library.unreadable[:5000]))
        self.save.setEnabled(bool(library.series or library.photos))
        self.leave()
        self.search.blockSignals(True)
        self.search.clear()
        self.search.blockSignals(False)
        self.settings.show_library(library)
        self.details.library = library
        self.scans.make_room(library.series)
        self.other.setEnabled(bool(library.series or library.photos))
        self.sidebar.show_library(library)
        self.sidebar.setVisible(bool(library.series or library.photos or library.unreadable))
        first = self.sidebar.currentItem()
        self.show_filter(first.data(Qt.ItemDataRole.UserRole) if first else None)

    # ---- the list

    @property
    def view(self) -> SeriesTable | PhotoList:
        return self.photos if self.filter and self.filter.of == PHOTOS else self.scans

    def items(self) -> list:
        return self.library.photos if self.view is self.photos else self.library.series

    def show_filter(self, chosen: Filter | None) -> None:
        self.filter = chosen
        photos = chosen is not None and chosen.of == PHOTOS
        self.search.setPlaceholderText("Search, e.g. canon may 2024" if photos else "Search, e.g. MR brain 2024")
        self.update_list()

    def update_list(self) -> None:
        if self.filter and self.filter.of == UNREADABLE:
            self.search.setEnabled(False)
            self.settings.hide()
            self.lists.setCurrentWidget(self.unreadable)
            self.details.show_nothing("")
            return
        self.search.setEnabled(True)
        query, view = self.search.text(), self.view
        scans = view is self.scans
        rows = [i for i in self.items() if (not self.filter or self.filter.keeps(i)) and matches(self.texts[id(i)], query)]
        if scans:
            rows = self.settings.pick(rows)
            self.settings.count(rows, searched=bool(query.strip()))
        self.settings.setVisible(scans)
        view.rows.show(rows)
        if isinstance(view, SeriesTable) and view.horizontalHeader().sortIndicatorSection() >= 0:
            view.rows.sort(view.horizontalHeader().sortIndicatorSection(), view.horizontalHeader().sortIndicatorOrder())
        if rows:
            self.lists.setCurrentWidget(view)
            view.setCurrentIndex(view.rows.index(0, 0))
            return
        self.empty.setText(
            "Nothing matches. Use fewer words, or clear the search and the choices above."
            if self.items()
            else "There are no scans or photos in this folder.\nChoose another one with “Other folder”."
        )
        self.lists.setCurrentWidget(self.empty)
        self.details.show_nothing("")

    def show_details(self, *_) -> None:
        view = self.view
        index = view.currentIndex()
        if index.isValid() and index.row() < len(view.rows.rows):
            item = view.rows.rows[index.row()]
            self.details.show_photo(item) if isinstance(item, Photo) else self.details.show_series(item)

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
        library, shown, chosen = self.library, list[Any](self.view.rows.rows), list[Any](self.view.chosen())
        photos = self.view is self.photos
        what = ("photo", "photos") if photos else ("series", "series")
        both = [plural(len(library.series), "series", "series")] if library.series else []
        both += [plural(len(library.photos), "photo")] if library.photos else []
        found: list[Scope] = [(f"Everything: {' and '.join(both)}", library.series, library.photos)]
        parts = [("What the list shows", shown)] if shown and len(shown) < len(self.items()) else []
        if 1 < len(chosen) < len(shown):
            parts.append(("Selected", chosen))
        for name, items in parts:
            found.append((f"{name}: {plural(len(items), *what)}", [] if photos else items, items if photos else []))
        return found

    def compare(self) -> None:
        if folder := QFileDialog.getExistingDirectory(self, "Compare with which folder?"):
            CompareDialog(self.library, folder, self).exec()

    def open_save(self) -> None:
        if self.save.isEnabled():
            dialog = SaveDialog(self.library, self.scopes(), self, pictures=self.view is self.photos)
            dialog.look_at.connect(self.look_at)
            dialog.exec()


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
        self.found.back.clicked.connect(lambda: self.pages.setCurrentWidget(self.start))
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
        self.found.details.close_loaders()
        self.found.photos.rows.thumbnails.close()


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
    app.setStyle("Fusion")  # the same look and behaviour on every system
    theme.apply(app)
    app.styleHints().colorSchemeChanged.connect(lambda *_: theme.apply(app))
    window = Window()
    window.show()
    if folder:
        window.open_folder(folder)
    return app.exec()
