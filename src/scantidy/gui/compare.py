"""Who is in both folders? Progress, and then the answer."""

from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QProgressBar,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)  # fmt: skip

from scantidy.gui.basics import button, label
from scantidy.gui.work import Work
from scantidy.learn.compare import Comparison, compare
from scantidy.model import Library, plural

MOST = 1000  # rows shown; the saved list has all


class CompareDialog(QDialog):
    def __init__(self, library: Library, folder: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Compare two folders")
        self.resize(680, 480)
        self.result_: Comparison | None = None
        self.names = [os.path.basename(library.root) or library.root, os.path.basename(folder) or folder]
        self.pages = QStackedWidget()
        self.pages.addWidget(self.build_wait())
        self.pages.addWidget(self.build_answer())
        QVBoxLayout(self).addWidget(self.pages)
        self.work = Work(compare, library, folder)
        self.work.progress.connect(self.show_progress)
        self.work.done.connect(self.show_answer)
        self.work.failed.connect(self.show_error)
        self.work.start()

    def build_wait(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.saying, self.bar = label(f"Comparing with “{self.names[1]}”", "heading"), QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 0)
        self.stop = button("Stop", action=self.reject)
        layout.addStretch()
        layout.addWidget(self.saying)
        layout.addWidget(self.bar)
        layout.addWidget(self.stop, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addStretch()
        return page

    def build_answer(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)
        self.headline, self.summary, self.notes = label("", "title"), label(), label("", "quiet")
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels([f"In “{self.names[0]}”", f"In “{self.names[1]}”", "Why"])
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setShowGrid(False)
        self.table.setWordWrap(False)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft)
        self.table.horizontalHeader().setHighlightSections(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.keep = button("Save the list", action=self.save_list)
        below = QHBoxLayout()
        below.addWidget(self.keep)
        below.addStretch()
        below.addWidget(button("Done", "main", self.accept))
        for part in (self.headline, self.summary):
            layout.addWidget(part)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.notes)
        layout.addStretch()
        layout.addLayout(below)
        return page

    def show_progress(self, done: int, total: int) -> None:
        self.bar.setRange(0, total)
        self.bar.setValue(done)

    def show_error(self, text: str) -> None:
        self.saying.setText(text)
        self.bar.hide()
        self.stop.setText("Close")

    def show_answer(self, result: Comparison) -> None:
        self.result_ = result
        sizes = " and ".join(f"{plural(n, 'patient')} in “{name}”" for n, name in zip(result.people, self.names))
        advice = " Do not train a model on one folder and test it on the other, as long as they are in both." if result.found else ""
        self.headline.setText(result.headline)
        self.summary.setText(f"Compared: {sizes}.{advice}")
        self.table.setRowCount(min(len(result.found), MOST))
        for row, one in enumerate(result.found[:MOST]):
            for column, (text, file) in enumerate(((one.first, one.first_file), (one.second, one.second_file), (", ".join(one.why), ""))):
                item = QTableWidgetItem(text or file)
                item.setToolTip(file or text)
                self.table.setItem(row, column, item)
        self.notes.setText("\n".join(result.notes))
        self.table.setVisible(bool(result.found))
        self.keep.setVisible(bool(result.found))
        self.notes.setVisible(bool(result.notes))
        self.pages.setCurrentIndex(1)

    def save_list(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save the list", "in both folders.csv", "Table (*.csv)")
        if path and self.result_:
            self.result_.save(path)

    def done(self, result: int) -> None:
        if self.work.isRunning():
            self.work.done.disconnect()
            self.work.failed.disconnect()
            self.work.end()
            self.work.wait(5000)
        super().done(result)
