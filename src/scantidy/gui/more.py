"""Choose by any DICOM field: first which one, then which values or which range."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QSortFilterProxyModel, Qt, Signal
from PySide6.QtGui import QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QStackedWidget,
    QTableView,
    QVBoxLayout,
    QWidget,
)  # fmt: skip

from scantidy.fields import Field, fields_here, find_field, read_field, values_here
from scantidy.gui.basics import button, label
from scantidy.gui.work import Work
from scantidy.model import Library, Series, plural
from scantidy.settings import Choice, how_many

FIELD = Qt.ItemDataRole.UserRole
MOST = 500  # values shown; a field with more is chosen by a range or by searching


class MoreFields(QDialog):
    chosen = Signal(object)  # a Field
    removed = Signal(object)

    def __init__(self, library: Library, choice: Choice, change: Field | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Choose by any field")
        self.resize(620, 560)
        self.library, self.choice, self.change = library, choice, change
        self.field: Field | None = None
        self.work: Work | None = None
        self.pages = QStackedWidget()
        for page in (self.build_wait(), self.build_fields(), self.build_values()):
            self.pages.addWidget(page)
        QVBoxLayout(self).addWidget(self.pages)
        if change:
            self.show_values(change)
        else:
            self.run("Looking which fields there are", fields_here, self.show_fields, library)

    # ---- reading

    def build_wait(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.saying, self.bar = label("", "heading"), QProgressBar()
        self.bar.setTextVisible(False)
        layout.addStretch()
        layout.addWidget(self.saying)
        layout.addWidget(self.bar)
        layout.addStretch()
        return page

    def run(self, text: str, task: Callable, then: Callable, *arguments) -> None:
        self.saying.setText(text)
        self.bar.setRange(0, 0)
        self.pages.setCurrentIndex(0)
        self.work = Work(task, *arguments)
        self.work.progress.connect(self.show_progress)
        self.work.done.connect(then)
        self.work.failed.connect(self.saying.setText)
        self.work.start()

    def show_progress(self, done: int, total: int) -> None:
        self.bar.setRange(0, total)
        self.bar.setValue(done)

    def done(self, result: int) -> None:
        if self.work and self.work.isRunning():
            self.work.done.disconnect()
            self.work.end()
            self.work.wait(5000)
        super().done(result)

    # ---- first page: which field

    def build_fields(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(8)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search, e.g. echo time, age, tube current")
        self.search.setClearButtonEnabled(True)
        self.model = QStandardItemModel(0, 2)
        self.model.setHorizontalHeaderLabels(["Field", "Found in this folder"])
        self.proxy = QSortFilterProxyModel()
        self.proxy.setSourceModel(self.model)
        self.proxy.setFilterCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setHighlightSections(False)
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft)
        self.table.setColumnWidth(0, 230)
        self.table.clicked.connect(self.pick_field)
        self.table.activated.connect(self.pick_field)
        self.other = button("", "link", self.pick_other)
        self.other.hide()
        self.search.textChanged.connect(self.narrow)
        self.search.returnPressed.connect(self.pick_first)
        layout.addWidget(self.search)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.other, 0, Qt.AlignmentFlag.AlignLeft)
        return page

    def show_fields(self, found: list[tuple[Field, list[str]]]) -> None:
        for field, values in found:
            more = f", and {len(values) - 5} more" if len(values) > 5 else ""
            row = [QStandardItem(field.title), QStandardItem(", ".join(values[:5]) + more)]
            for item in row:
                item.setEditable(False)
                item.setToolTip(item.text())
            row[0].setData(field, FIELD)
            self.model.appendRow(row)
        self.pages.setCurrentIndex(1)
        self.search.setFocus()

    def narrow(self, text: str) -> None:
        self.proxy.setFilterFixedString(text.strip())
        try:
            field = find_field(text) if text.strip() else None
        except ValueError:
            field = None
        listed = field and any(self.model.item(r).data(FIELD).tag == field.tag for r in range(self.model.rowCount()))
        self.other.setVisible(bool(field and not listed))  # rare fields and private numbers such as 0019,100C
        self.other.setText(f"Look for “{field.title}” in all scans" if field else "")

    def pick_field(self, index) -> None:
        found = self.proxy.index(index.row(), 0).data(FIELD)
        self.read(Field(found.tag, found.title, found.vr))

    def pick_first(self) -> None:
        if self.proxy.rowCount():
            self.pick_field(self.proxy.index(0, 0))
        elif self.other.isVisible():
            self.pick_other()

    def pick_other(self) -> None:
        self.read(find_field(self.search.text()))

    def read(self, field: Field) -> None:
        self.run(f"Reading “{field.title}”", read_field, self.show_values, self.library, field)

    # ---- second page: which values

    def build_values(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(8)
        self.title = label("", "title")
        self.range = QWidget()
        row = QHBoxLayout(self.range)
        row.setContentsMargins(0, 0, 0, 0)
        self.low, self.high = QLineEdit(), QLineEdit()
        for text, box in (("From", self.low), ("to", self.high)):
            box.setFixedWidth(120)
            box.setAccessibleName(text)
            box.textChanged.connect(self.count)
            row.addWidget(label(text, wrap=False))
            row.addWidget(box)
        row.addStretch()
        self.list = QListWidget()
        self.list.setObjectName("values")
        self.list.setAccessibleName("Values")
        self.list.itemChanged.connect(self.count)
        self.left = label("", "quiet")
        self.back = button("Other field", action=self.go_back)
        self.remove = button("Remove", action=self.take_away)
        self.show_them = button("Show these scans", "main", self.finish)
        below = QHBoxLayout()
        below.addWidget(self.back)
        below.addWidget(self.remove)
        below.addStretch()
        below.addWidget(self.show_them)
        for part in (self.title, self.range):
            layout.addWidget(part)
        layout.addWidget(self.list, 1)
        layout.addWidget(self.left)
        layout.addLayout(below)
        return page

    def show_values(self, field: Field) -> None:
        self.field = field
        others = Choice(self.choice.wanted, [f for f in self.choice.fields if f is not self.change])
        self.rest = others.pick(self.library.series, self.library)
        values = values_here(field, self.rest, self.library)
        self.title.setText(field.title)
        self.range.setVisible(field.ranged)
        for box, limit in ((self.low, field.low), (self.high, field.high)):
            box.setPlaceholderText("2024 or 2024-05" if field.vr == "DA" else "years" if field.vr == "AS" else "any")
            box.setText("" if limit is None else field.show(limit))
        self.list.blockSignals(True)
        self.list.clear()
        for value, people in values[:MOST]:
            item = QListWidgetItem(f"{value or 'Not stored'}   ({plural(people, 'patient')})")
            item.setData(FIELD, value.casefold())
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if value.casefold() in field.values else Qt.CheckState.Unchecked)
            self.list.addItem(item)
        self.list.blockSignals(False)
        self.back.setVisible(self.change is None)
        self.remove.setVisible(self.change is not None)
        self.pages.setCurrentIndex(2)
        self.count()

    def wanted(self) -> Field:
        """A new field, so that nothing changes in the window before the person agrees."""
        assert self.field is not None
        made = Field(self.field.tag, self.field.title, self.field.vr, self.field.found)
        if made.ranged:
            made.limit(self.low.text(), self.high.text())
        items = [self.list.item(i) for i in range(self.list.count())]
        made.values = {i.data(FIELD) for i in items if i.checkState() == Qt.CheckState.Checked and made.inside(i.data(FIELD))}
        return made

    def count(self, *_) -> None:
        """How many are left, while typing and ticking."""
        try:
            wanted = self.wanted()
        except ValueError as error:
            self.left.setText(str(error))
            self.show_them.setEnabled(False)
            return
        for item in (self.list.item(i) for i in range(self.list.count())):
            item.setHidden(not wanted.inside(item.data(FIELD)))
        empty = not wanted.values and wanted.low is None and wanted.high is None
        found: list[Series] = [] if empty else [s for s in self.rest if wanted.fits(s)]
        self.left.setText(
            ("Tick values, or give a range." if wanted.ranged else "Tick one or more values.")
            if empty
            else f"{plural(how_many(found, self.library), 'patient')}, {plural(len(found), 'series', 'series')}"
        )
        self.show_them.setEnabled(bool(found))

    def go_back(self) -> None:
        if self.model.rowCount():
            self.pages.setCurrentIndex(1)

    def take_away(self) -> None:
        self.removed.emit(self.change)
        self.accept()

    def finish(self) -> None:
        self.chosen.emit(self.wanted())
        self.accept()
