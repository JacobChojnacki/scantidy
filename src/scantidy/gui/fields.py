"""Every field of one DICOM file, with a search box."""

from __future__ import annotations

import warnings

from collections.abc import Sequence

import pydicom

from PySide6.QtCore import QSortFilterProxyModel, Qt
from PySide6.QtGui import QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QAbstractItemView, QDialog, QLineEdit, QTableView, QVBoxLayout, QWidget

from scantidy.gui.basics import label
from scantidy.model import human_size, plural


class Fields(QDialog):
    def __init__(
        self,
        title: str,
        rows: list[tuple[str, str, str]],
        head: Sequence[str] = ("Field", "Number", "Value"),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("All fields")
        self.resize(780, 620)
        self.model = QStandardItemModel(0, 3)
        self.model.setHorizontalHeaderLabels(list(head))
        for row in rows:
            items = [QStandardItem(text) for text in row]
            for item in items:
                item.setEditable(False)
            self.model.appendRow(items)
        self.proxy = QSortFilterProxyModel()
        self.proxy.setSourceModel(self.model)
        self.proxy.setFilterKeyColumn(-1)
        self.proxy.setFilterCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        search = QLineEdit()
        search.setPlaceholderText("Search in names and values")
        search.setClearButtonEnabled(True)
        search.textChanged.connect(self.proxy.setFilterFixedString)
        table = QTableView()
        table.setModel(self.proxy)
        table.setShowGrid(False)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.verticalHeader().hide()
        table.verticalHeader().setDefaultSectionSize(26)
        table.horizontalHeader().setStretchLastSection(True)
        table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft)
        table.setColumnWidth(0, 290)
        table.setColumnWidth(1, 110)
        layout = QVBoxLayout(self)
        layout.addWidget(label(title, "quiet"))
        layout.addWidget(search)
        layout.addWidget(table)


def all_fields(path: str) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []

    def visit(dataset: pydicom.Dataset, before: str) -> None:
        for tag in dataset.keys():  # noqa: SIM118  (a dataset yields elements, not tags)
            try:
                element = dataset[tag]
            except Exception:
                rows.append((f"{before}Unreadable field", str(tag), ""))
                continue
            name = f"{before}{element.name.strip('[]')}"
            if element.VR == "SQ":
                items = element.value or []
                rows.append((name, str(tag), plural(len(items), "entry", "entries")))
                for item in items:
                    visit(item, before + "    ")
            else:
                value = element.value
                shown = human_size(len(value)) if isinstance(value, bytes) and len(value) > 64 else str(value)
                rows.append((name, str(tag), shown.replace("\n", " ")[:2000]))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = pydicom.dcmread(path, stop_before_pixels=True, force=True)
        visit(getattr(dataset, "file_meta", None) or pydicom.Dataset(), "")
        visit(dataset, "")
    return rows
