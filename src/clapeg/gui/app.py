"""The main window: choose a folder, see what is in it, save a copy."""

from __future__ import annotations

import os
import sys

from collections import Counter

from PySide6.QtCore import QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QDialog,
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

from clapeg.drives import removable_drives
from clapeg.gui import theme
from clapeg.gui.details import Details, label
from clapeg.gui.lists import PhotoList, SeriesTable
from clapeg.gui.save import SaveDialog
from clapeg.gui.work import Work
from clapeg.model import Library, matches, plural
from clapeg.read.cache import Cache
from clapeg.scan import scan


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
        text = label("Scans and photos in it are found, sorted and checked.\nThe folder itself is never changed.", "quiet", wrap=False)
        text.setAlignment(centre)
        choose = QPushButton("Choose a folder")
        choose.setProperty("role", "main")
        choose.clicked.connect(self.choose)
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
        while self.places.count():
            self.places.takeAt(0).widget().deleteLater()
        for text, path in places[:6]:
            button = QPushButton(text)
            button.setToolTip(path)
            button.clicked.connect(lambda _=False, p=path: self.chosen.emit(p))
            self.places.addWidget(button)
        if recent:
            forget = QPushButton("Forget these folders")
            forget.setProperty("role", "link")
            forget.setToolTip("Deletes everything clapeg remembers about them. The folders themselves stay as they are.")
            forget.clicked.connect(self.forget)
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
    """What was found: two lists, one search box, one picture."""

    def __init__(self) -> None:
        super().__init__()
        self.library = Library("")
        self.summary = label("", wrap=False)
        self.unreadable = QPushButton()
        self.unreadable.setProperty("role", "link")
        self.unreadable.clicked.connect(self.list_unreadable)
        self.back = QPushButton("Other folder")
        self.save = QPushButton("Save a copy")
        self.save.setProperty("role", "main")
        self.save.clicked.connect(self.open_save)

        self.tabs = QButtonGroup(self)
        self.scans_tab, self.photos_tab = QPushButton(), QPushButton()
        for number, tab in enumerate((self.scans_tab, self.photos_tab)):
            tab.setProperty("role", "tab")
            tab.setCheckable(True)
            self.tabs.addButton(tab, number)
        self.tabs.idClicked.connect(self.show_tab)

        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setFixedWidth(300)
        self.kind = QComboBox()
        self.kind.setAccessibleName("Type")
        self.only = QPushButton()
        self.only.setCheckable(True)
        self.wait = QTimer(self, singleShot=True, interval=120)
        self.wait.timeout.connect(self.filter)
        self.search.textChanged.connect(self.wait.start)
        self.kind.currentIndexChanged.connect(self.filter)
        self.only.toggled.connect(self.filter)

        self.scans, self.photos = SeriesTable(), PhotoList()
        self.scans.selectionModel().selectionChanged.connect(self.show_details)
        self.photos.selectionModel().selectionChanged.connect(self.show_details)
        self.empty = label("", "quiet")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lists = QStackedWidget()
        for widget in (self.scans, self.photos, self.empty):
            self.lists.addWidget(widget)
        self.details = Details()

        split = QSplitter()
        split.setHandleWidth(10)
        split.setChildrenCollapsible(False)
        split.addWidget(self.lists)
        split.addWidget(self.details)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([960, 380])

        top = QHBoxLayout()
        top.addWidget(self.summary)
        top.addWidget(self.unreadable)
        top.addStretch()
        top.addWidget(self.back)
        top.addWidget(self.save)
        tools = QHBoxLayout()
        tools.setSpacing(8)
        tools.addWidget(self.scans_tab)
        tools.addWidget(self.photos_tab)
        tools.addStretch()
        tools.addWidget(self.only)
        tools.addWidget(self.kind)
        tools.addWidget(self.search)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 16)
        layout.setSpacing(8)
        layout.addLayout(top)
        layout.addLayout(tools)
        layout.addWidget(split, 1)
        for key, action in (("Ctrl+F", self.search.setFocus), ("Ctrl+S", self.open_save)):
            QShortcut(QKeySequence(key), self, activated=action)

    @property
    def tab(self) -> int:
        return self.tabs.checkedId()

    def show_library(self, library: Library) -> None:
        self.library = library
        self.search_texts = {id(item): item.search_text() for item in (*library.series, *library.photos)}
        patients = len({s.patient for s in library.series if s.patient})
        parts = []
        if library.series:
            parts.append(f"{plural(library.image_count, 'image')} of {plural(patients, 'patient')}")
        if library.photos:
            parts.append(plural(len(library.photos), "photo"))
        name = os.path.basename(library.root) or library.root
        text = " and ".join(parts) or "Nothing found"
        self.summary.setText(f"{text} in “{name}”" + (". Stopped early: this is only a part." if library.stopped else ""))
        self.summary.setToolTip(library.root)
        self.unreadable.setText(plural(len(library.unreadable), "file could", "files could") + " not be read")
        self.unreadable.setVisible(bool(library.unreadable))
        self.scans_tab.setText(f"Scans {len(library.series):,}")
        self.photos_tab.setText(f"Photos {len(library.photos):,}")
        self.scans_tab.setVisible(bool(library.series) or not library.photos)
        self.photos_tab.setVisible(bool(library.photos))
        self.save.setEnabled(bool(library.series or library.photos))
        first = 0 if library.series or not library.photos else 1
        self.tabs.button(first).setChecked(True)
        self.show_tab(first)

    def items(self) -> list:
        return self.library.photos if self.tab else self.library.series

    def show_tab(self, number: int) -> None:
        for widget in (self.search, self.kind, self.only):
            widget.blockSignals(True)
        self.search.clear()
        self.search.setPlaceholderText("Search, e.g. canon may 2024" if number else "Search, e.g. MR brain 2024")
        names = [p.year or "No date" for p in self.library.photos] if number else [s.modality or "No type" for s in self.library.series]
        counts = Counter(names)
        self.kind.clear()
        self.kind.addItem("All years" if number else "All types", None)
        for name, count in sorted(counts.items(), reverse=bool(number)):
            self.kind.addItem(f"{name} ({count:,})", name)
        self.kind.setVisible(len(counts) > 1)
        troubled = sum(self.needs_look(item) for item in self.items())
        self.only.setText(f"Needs a look ({troubled:,})")
        self.only.setVisible(troubled > 0)
        self.only.setChecked(False)
        for widget in (self.search, self.kind, self.only):
            widget.blockSignals(False)
        self.filter()

    @staticmethod
    def needs_look(item) -> bool:
        return any(f.code != "location" for f in item.findings)

    def filter(self) -> None:
        query, kind, only = self.search.text(), self.kind.currentData(), self.only.isChecked()
        rows = []
        for item in self.items():
            own = (item.year or "No date") if self.tab else (item.modality or "No type")
            if (kind is None or own == kind) and (not only or self.needs_look(item)) and matches(self.search_texts[id(item)], query):
                rows.append(item)
        view = self.photos if self.tab else self.scans
        view.rows.show(rows)
        if not self.tab:
            header = view.horizontalHeader()
            if header.sortIndicatorSection() >= 0:
                view.rows.sort(header.sortIndicatorSection(), header.sortIndicatorOrder())
        if rows:
            self.lists.setCurrentIndex(self.tab)
            view.setCurrentIndex(view.rows.index(0, 0) if not self.tab else view.rows.index(0))
        else:
            if self.items():
                self.empty.setText("Nothing matches. Use fewer words, or clear the search.")
            else:
                self.empty.setText("There are no scans or photos in this folder.\nChoose another one with “Other folder”.")
            self.lists.setCurrentIndex(2)
            self.details.show_nothing("")

    def chosen(self) -> list:
        return (self.photos if self.tab else self.scans).chosen()

    def show_details(self, *_) -> None:
        view = self.photos if self.tab else self.scans
        index = view.currentIndex()
        if not index.isValid() or index.row() >= len(view.rows.rows):
            return
        item = view.rows.rows[index.row()]
        self.details.show_photo(item) if self.tab else self.details.show_series(item)

    def scopes(self) -> list:
        library, shown, chosen = self.library, (self.photos if self.tab else self.scans).rows.rows, self.chosen()
        what = ("photo", "photos") if self.tab else ("series", "series")
        everything = " and ".join(
            filter(
                None,
                (
                    plural(len(library.series), "series", "series") if library.series else "",
                    plural(len(library.photos), "photo") if library.photos else "",
                ),
            )
        )
        found = [(f"Everything: {everything}", library.series, library.photos)]
        if len(shown) < len(self.items()) and shown:
            found.append((f"What the search shows: {plural(len(shown), *what)}", *(([], shown) if self.tab else (shown, []))))
        if len(chosen) > 1 and len(chosen) < len(shown):
            found.append((f"Selected: {plural(len(chosen), *what)}", *(([], chosen) if self.tab else (chosen, []))))
        return found

    def open_save(self) -> None:
        if self.save.isEnabled():
            SaveDialog(self.library, self.scopes(), self, pictures=bool(self.tab)).exec()

    def list_unreadable(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Files that could not be read")
        dialog.resize(720, 400)
        text = QTextEdit(readOnly=True)
        text.setPlainText("\n\n".join(f"{path}\n{reason}" for path, reason in self.library.unreadable[:5000]))
        QVBoxLayout(dialog).addWidget(text)
        dialog.exec()


class Window(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("clapeg")
        self.resize(1360, 820)
        self.setMinimumSize(980, 600)
        self.start, self.reading, self.found = Start(), Reading(), Found()
        self.pages = QStackedWidget()
        for page in (self.start, self.reading, self.found):
            self.pages.addWidget(page)
        self.setCentralWidget(self.pages)
        self.work: Work | None = None
        self.start.chosen.connect(self.open_folder)
        self.reading.stop.clicked.connect(lambda: self.work and self.work.end())
        self.found.back.clicked.connect(lambda: self.pages.setCurrentWidget(self.start))
        QShortcut(QKeySequence.StandardKey.Open, self, activated=self.start.choose)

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
        (self.found.photos if self.found.tab else self.found.scans).setFocus()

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
    return [value] if isinstance(value, str) else list(value or [])


def remember_folder(path: str) -> None:
    folders = [path, *(p for p in recent_folders() if p != path)]
    for old in folders[5:]:
        Cache(old).forget()  # patient data of folders no longer listed does not stay behind
    QSettings().setValue("recent", folders[:5])


def run(folder: str = "") -> int:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("clapeg")
    app.setOrganizationName("clapeg")
    app.setStyle("Fusion")  # the same look and behaviour on every system
    theme.apply(app)
    app.styleHints().colorSchemeChanged.connect(lambda *_: theme.apply(app))
    window = Window()
    window.show()
    if folder:
        window.open_folder(folder)
    return app.exec()
