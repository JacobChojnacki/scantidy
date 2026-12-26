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

from scantidy.fields import ANY, Fact, Field, everything_here, examples, find_field, read_field, values_here
from scantidy.gui.basics import button, label
from scantidy.gui.work import Work
from scantidy.model import Library, Series, plural
from scantidy.settings import Choice, how_many

FIELD, GROUP = Qt.ItemDataRole.UserRole, Qt.ItemDataRole.UserRole + 1
ALL = "All"
ORDER = ["Patient", "Scanner", "Image", "Study"]
DICOM_GROUPS = {0x0010: "Patient", 0x0018: "Scanner", 0x0028: "Image"}
MOST = 500  # values shown; a field with more is chosen by a range or by searching


def group_of(field: Field) -> str:
    """Where to look for a field: what a table says, the patient, the scanner, the image or the study."""
    if isinstance(field, Fact):
        return field.group or "Tables"
    return DICOM_GROUPS.get(field.tag.group, "Study") if not isinstance(field.tag, str) else "Study"


class InGroups(QSortFilterProxyModel):
    """One group of fields. A search looks in all of them."""

    group = ""

    def filterAcceptsRow(self, row: int, parent) -> bool:
        if not super().filterAcceptsRow(row, parent):
            return False
        searched = bool(self.filterRegularExpression().pattern())
        return searched or not self.group or self.sourceModel().index(row, 0, parent).data(GROUP) == self.group


class MoreFields(QDialog):
    chosen = Signal(object)  # a Field
    removed = Signal(object)

    def __init__(
        self,
        library: Library,
        choice: Choice,
        change: Field | None = None,
        start: Field | None = None,
        parent: QWidget | None = None,
        only: str = "",
        done: str = "Show these scans",
    ) -> None:
        """With `only`, a field is all that is asked for, and not its values."""
        super().__init__(parent)
        self.only, self.done_text = only, done
        self.setWindowTitle(only or "Choose by any field")
        self.resize(760, 560)
        self.library, self.choice, self.change = library, choice, change
        self.field: Field | None = None
        self.work: Work | None = None
        self.pages = QStackedWidget()
        for page in (self.build_wait(), self.build_fields(), self.build_values()):
            self.pages.addWidget(page)
        QVBoxLayout(self).addWidget(self.pages)
        self.alone = change is not None or start is not None  # came straight to the values
        if first := change or start:
            self.show_values(first)
        else:
            self.run("Looking which fields there are", everything_here, self.show_fields, library)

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
        self.model = QStandardItemModel(0, 3)
        self.model.setHorizontalHeaderLabels(["Field", "From", "Values"])
        self.proxy = InGroups()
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
        self.table.setColumnWidth(0, 210)
        self.table.setColumnWidth(1, 110)
        self.table.clicked.connect(self.pick_field)
        self.table.activated.connect(self.pick_field)
        self.other = button("", "link", self.pick_other)
        self.other.hide()
        self.search.textChanged.connect(self.narrow)
        self.search.returnPressed.connect(self.pick_first)
        self.nothing = label(
            "The files in this folder say nothing about the patient or the scanner. NIfTI files never do.\n\n"
            "If you have a table with patient IDs, for example with age or diagnosis, save it as CSV in this folder and open the folder again. "
            "Its columns then appear here.",
            "quiet",
        )
        self.groups = QListWidget()
        self.groups.setObjectName("values")
        self.groups.setFixedWidth(150)
        self.groups.setAccessibleName("Groups of fields")
        self.groups.currentTextChanged.connect(self.show_group)
        both = QHBoxLayout()
        both.addWidget(self.groups)
        both.addWidget(self.table, 1)
        layout.addWidget(self.search)
        layout.addWidget(self.nothing)
        layout.addLayout(both, 1)
        layout.addWidget(self.other, 0, Qt.AlignmentFlag.AlignLeft)
        return page

    def show_fields(self, found: list[tuple[Field, list[str]]]) -> None:
        there = list(dict.fromkeys(group_of(f) for f, _ in found))  # tables first, they are the ones that were added on purpose
        self.groups.addItems([ALL, *(g for g in there if g not in ORDER), *(g for g in ORDER if g in there)])
        self.groups.setVisible(self.groups.count() > 2)
        for field, values in found:
            source = field.source if isinstance(field, Fact) else "DICOM"
            row = [QStandardItem(field.title), QStandardItem(source.rsplit("/", 1)[-1]), QStandardItem(examples(values, 5))]
            for item in row:
                item.setEditable(False)
                item.setToolTip(item.text())
            row[0].setData(field, FIELD)
            row[0].setData(group_of(field), GROUP)
            self.model.appendRow(row)
        self.nothing.setVisible(not found)
        self.table.setVisible(bool(found))
        self.groups.setCurrentRow(0)
        self.pages.setCurrentIndex(1)
        self.search.setFocus()

    def show_group(self, name: str) -> None:
        self.proxy.group = "" if name == ALL else name
        self.proxy.invalidate()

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
        self.read(found.fresh())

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
        self.show_them = button(self.done_text, "main", self.finish)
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
        if self.only:
            self.chosen.emit(field)
            self.accept()
            return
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
        known = {self.library.person(s) for s in self.rest if any(field.of(s) or ())} - {""}
        if len(values) > 3 and values[-1][0] == "":  # known only for some: a mutation, a drug, a contrast agent
            values.insert(0, (ANY, len(known)))
        for value, people in values[:MOST]:
            item = QListWidgetItem(f"{'Any value' if value == ANY else value or 'Not stored'}   ({plural(people, 'patient')})")
            item.setData(FIELD, value.casefold())
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if value.casefold() in field.values else Qt.CheckState.Unchecked)
            self.list.addItem(item)
        self.list.blockSignals(False)
        self.back.setVisible(not self.alone)
        self.remove.setVisible(self.change is not None)
        self.pages.setCurrentIndex(2)
        self.count()

    def wanted(self) -> Field:
        """A new field, so that nothing changes in the window before the person agrees."""
        assert self.field is not None
        made = self.field.fresh()
        if made.ranged:
            made.limit(self.low.text(), self.high.text())
        items = [self.list.item(i) for i in range(self.list.count())]
        ticked = {i.data(FIELD) for i in items if i.checkState() == Qt.CheckState.Checked}
        made.values = {v for v in ticked if v == ANY or made.inside(v)}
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
            item.setHidden(item.data(FIELD) != ANY and not wanted.inside(item.data(FIELD)))
        empty = not wanted.values and wanted.low is None and wanted.high is None
        found: list[Series] = [] if empty else [s for s in self.rest if wanted.fits(s)]
        self.left.setText(
            ("Tick values, or give a range." if wanted.ranged else "Tick one or more values.")
            if empty
            else f"{plural(how_many(found, self.library), 'patient')}, {plural(len(found), 'scan')}"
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
