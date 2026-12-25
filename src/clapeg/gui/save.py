"""The one dialog for saving: what kind of copy, of what, and where."""

from __future__ import annotations

import os

from datetime import date
from pathlib import Path

from PySide6.QtCore import QSettings, QStandardPaths, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)  # fmt: skip

from clapeg.gui.details import label
from clapeg.gui.work import Work
from clapeg.model import Library, Photo, Series, human_size, plural
from clapeg.save.files import Result, new_folder
from clapeg.save.private import save_without_details  # fmt: skip
from clapeg.save.sorted import save_sorted
from clapeg.save.tables import held_back_table, save_photo_table, save_series_table

SORTED, PRIVATE, TABLE, SPLIT = range(4)
KINDS = [
    (
        "Sorted copy",
        "Folders by type, patient, study and series. Every file is compared with the original after copying.",
        "Save sorted copy",
    ),
    (
        "Copy without patient details",
        "For sharing. Removes names, IDs, dates, hospital, location, and writing inside ultrasound images.",
        "Save copy for sharing",
    ),
    ("Table", "Two CSV files for Excel, R or Python: all series and all photos, with the problems found.", "Save table"),
    (
        "Split for machine learning",
        "Training, validation and test. Everything from one patient, and equal images, stay in one part. With a dataset card.",
        "Save split",
    ),
]


def save_table(library: Library, series: list[Series], photos: list[Photo], parent: str, progress, stop) -> Result:
    folder = new_folder(parent, f"clapeg table {date.today()}")
    folder.mkdir()
    if series:
        save_series_table(series, folder / "series.csv")
    if photos:
        save_photo_table(photos, folder / "photos.csv")
    return Result(folder, saved=bool(series) + bool(photos))


class SaveDialog(QDialog):
    def __init__(
        self, library: Library, scopes: list[tuple[str, list[Series], list[Photo]]], parent: QWidget | None = None, pictures: bool = False
    ) -> None:
        super().__init__(parent)
        self.pictures = pictures  # the photo list was in front
        self.setWindowTitle("Save a copy")
        self.setMinimumWidth(560)
        self.library, self.scopes = library, scopes
        self.work: Work | None = None
        self.result_: Result | None = None
        self.pages = QStackedWidget()
        self.pages.addWidget(self.build_choice())
        self.pages.addWidget(self.build_progress())
        self.pages.addWidget(self.build_result())
        QVBoxLayout(self).addWidget(self.pages)
        self.refresh()

    # ---- first page: the choice

    def build_choice(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)
        self.kinds = QButtonGroup(self)
        self.frames: list[QFrame] = []
        for number, (title, text, _) in enumerate(KINDS):
            frame = QFrame()
            frame.setObjectName("choice")
            inside = QVBoxLayout(frame)
            inside.setContentsMargins(14, 11, 14, 12)
            inside.setSpacing(4)
            button = QRadioButton(title)
            button.setProperty("role", "choice")
            button.setAccessibleDescription(text)
            self.kinds.addButton(button, number)
            inside.addWidget(button)
            explained = label(text, "quiet")
            explained.setContentsMargins(26, 0, 0, 0)
            inside.addWidget(explained)
            frame.mousePressEvent = lambda event, b=button: b.setChecked(True)
            frame.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
            layout.addWidget(frame)
            self.frames.append(frame)

        self.research = QCheckBox("Keep what research needs")
        self.research.setToolTip("Sex, age, size, weight, safe words of the series names, and dates moved by a secret number of days")
        self.research_text = label(
            "Sex, age, size, weight and series names stay. Dates are moved, so the time between visits stays true.", "quiet"
        )
        self.faces = QCheckBox("Hide faces")
        self.faces.setChecked(True)
        self.faces_text = label("Removes the face from head scans and covers faces in photos. The brain stays untouched.", "quiet")
        extra = self.frames[PRIVATE].layout()
        self.extra = QWidget()
        inside = QVBoxLayout(self.extra)
        inside.setContentsMargins(26, 8, 0, 0)
        inside.setSpacing(3)
        for box, text in ((self.research, self.research_text), (self.faces, self.faces_text)):
            inside.addWidget(box)
            text.setContentsMargins(26, 0, 0, 6)
            inside.addWidget(text)
        extra.addWidget(self.extra)

        row = QHBoxLayout()
        self.scope = QComboBox()
        self.scope.addItems([name for name, _, _ in self.scopes])
        self.scope.setVisible(len(self.scopes) > 1)
        self.scope.setCurrentIndex(len(self.scopes) - 1)
        self.scope.setAccessibleName("What to save")
        self.size = label("", "quiet", wrap=False)
        self.error = label("", "problem")
        self.error.hide()
        cancel, self.go = QPushButton("Cancel"), QPushButton()
        self.go.setProperty("role", "main")
        self.go.setDefault(True)
        cancel.clicked.connect(self.reject)
        self.go.clicked.connect(self.start)
        row.addWidget(self.scope)
        row.addWidget(self.size)
        row.addStretch()
        row.addWidget(cancel)
        row.addWidget(self.go)
        layout.addStretch()
        layout.addSpacing(4)
        layout.addWidget(self.error)
        layout.addLayout(row)
        self.kinds.button(SORTED).setChecked(True)
        self.kinds.idToggled.connect(lambda *_: self.refresh())
        self.scope.currentIndexChanged.connect(lambda *_: self.refresh())
        return page

    def refresh(self) -> None:
        kind = self.kinds.checkedId()
        _, series, photos = self.scopes[self.scope.currentIndex()]
        for number, frame in enumerate(self.frames):
            frame.setProperty("on", number == kind)
            frame.style().unpolish(frame)
            frame.style().polish(frame)
        self.extra.setVisible(kind == PRIVATE)
        for widget in (self.research, self.research_text):
            widget.setVisible(bool(series))
        size = sum(s.size for s in series) + sum(p.size for p in photos)
        self.size.setText("" if kind in (TABLE, SPLIT) else human_size(size))
        self.go.setText(KINDS[kind][2])
        self.go.setEnabled(bool(series or photos))
        self.adjustSize()

    def start(self) -> None:
        settings = QSettings()
        home = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
        before = str(settings.value("save_to", home))
        parent = QFileDialog.getExistingDirectory(self, "Where should the copy go?", before if os.path.isdir(before) else home)
        if parent:
            settings.setValue("save_to", parent)
            self.save_to(parent)

    def save_to(self, parent: str) -> None:
        kind = self.kinds.checkedId()
        _, series, photos = self.scopes[self.scope.currentIndex()]
        if kind == SPLIT:
            from clapeg.learn.split import save_split

            self.work = Work(save_split, self.library, series, photos, parent, pictures=self.pictures)
        elif kind == PRIVATE:
            from clapeg.clean.header import Options

            options = Options(research=self.research.isChecked(), hide_faces=self.faces.isChecked())
            self.work = Work(save_without_details, self.library, series, photos, parent, options=options)
        else:
            self.work = Work(save_sorted if kind == SORTED else save_table, self.library, series, photos, parent)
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
        self.stop = QPushButton("Stop")
        self.stop.clicked.connect(lambda: self.work and self.work.end())
        layout.addWidget(self.saying)
        layout.addWidget(self.bar)
        layout.addWidget(self.stop, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addStretch()
        return page

    def show_progress(self, done: int, total: int) -> None:
        self.bar.setRange(0, total)
        self.bar.setValue(done)
        self.saying.setText(
            f"{'Comparing' if self.kinds.checkedId() == SPLIT else 'Saving'} {done:,} of {total:,}" if total else "Preparing"
        )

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
        self.reasons = label("", "note")
        self.advice = label("", "quiet")
        self.show_held, self.show_links, self.open = (
            QPushButton("List of these files"),
            QPushButton("Show the code list"),
            QPushButton("Show in folder"),
        )
        for button in (self.show_held, self.show_links):
            button.setProperty("role", "link")
        close = QPushButton("Done")
        close.setProperty("role", "main")
        close.clicked.connect(self.accept)
        self.open.clicked.connect(lambda: open_path(self.result_.folder))
        self.show_links.clicked.connect(lambda: open_path(self.result_.link_table))
        self.show_held.clicked.connect(self.open_held)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(self.open)
        row.addWidget(close)
        left = Qt.AlignmentFlag.AlignLeft
        for widget, align in (
            (self.headline, None),
            (self.summary, None),
            (self.reasons, None),
            (self.show_held, left),
            (self.advice, None),
            (self.show_links, left),
        ):
            layout.addWidget(widget, 0, align) if align else layout.addWidget(widget)
        layout.addStretch()
        layout.addLayout(row)
        return page

    def show_result(self, result: Result) -> None:
        self.result_ = result
        kind = self.kinds.checkedId()
        self.headline.setText("Stopped" if result.stopped else "Saved" if result.saved else "Nothing was saved")
        checked = " Each one was compared with the original." if kind == SORTED and result.saved else ""
        self.summary.setText(f"{plural(result.saved, 'file')} in “{result.folder.name}”.{checked}")
        if result.left_out:
            copies = plural(len(result.left_out), "exact copy was", "exact copies were")
            self.summary.setText(f"{self.summary.text()} {copies} left out.")
        lines = list(result.changed)
        for files, one, many in (
            (result.held_back, "file was held back", "files were held back"),
            (result.failed, "file could not be saved", "files could not be saved"),
        ):
            if files:
                lines.append(f"{plural(len(files), one, many)}:")
                lines += [f"  {reason}" for reason in dict.fromkeys(reason for _, reason in files)][:4]
        if result.counts:
            parts = [f"{name}: {count:,} from {plural(groups, 'independent group')}" for name, (groups, count) in result.counts.items()]
            self.summary.setText("\n".join(["In “" + result.folder.name + "”:", *(p.capitalize() for p in parts)]))
            lines = result.notes
        self.reasons.setText(("\n\n" if result.counts else "\n").join(lines))
        self.reasons.setVisible(bool(lines))
        self.show_held.setVisible(bool(result.held_back or result.failed))
        self.advice.setText(
            "Before you share it, look through the images yourself: no program finds every name and every face. "
            "The list that links codes to patients stays on this computer."
        )
        self.advice.setVisible(kind == PRIVATE)
        self.show_links.setVisible(result.link_table is not None)
        self.pages.setCurrentIndex(2)

    def open_held(self) -> None:
        """Contains original paths, so it is stored with the private data and not in the copy."""
        from clapeg.read.cache import cache_folder

        path = cache_folder() / "held back.csv"
        held_back_table(self.result_, path)
        open_path(path)

    def reject(self) -> None:
        if self.work and self.work.isRunning():
            self.work.end()  # Escape during saving means Stop, never a half-hidden task
        else:
            super().reject()


def open_path(path: Path) -> None:
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
