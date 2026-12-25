"""The right-hand side: the picture, what is wrong with it, and its details."""

from __future__ import annotations

import warnings

import pydicom

from PySide6.QtCore import QPointF, QRectF, QSize, QSortFilterProxyModel, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFormLayout,
    QFrame,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableView,
    QVBoxLayout,
    QWidget,
)  # fmt: skip

from clapeg.geometry import floats
from clapeg.gui import theme
from clapeg.gui.pixels import Loader, load_photo, picture
from clapeg.gui.strip import SliceStrip
from clapeg.model import Photo, Series, human_size, nice_date, plural
from clapeg.read.pixels import Slice, frames_of, load_slice


def label(text: str = "", role: str = "", wrap: bool = True) -> QLabel:
    made = QLabel(text)
    made.setProperty("role", role)
    made.setWordWrap(wrap)
    made.setTextFormat(Qt.TextFormat.PlainText)  # text from files is never treated as HTML
    return made


class Picture(QWidget):
    """Shows one picture. Wheel: next slice. Drag: brightness and contrast. Double-click: reset."""

    turned = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.slice: Slice | None = None
        self.image = None
        self.window: tuple[float, float] | None = None  # centre, width; None = as stored in the file
        self.message = ""
        self.corner = ""
        self.grabbed: QPointF | None = None
        self.wheel = 0

    def show_slice(self, piece: Slice) -> None:
        self.slice, self.message = piece, ""
        self.redraw()

    def show_image(self, image) -> None:
        self.slice, self.image, self.message = None, image, ""
        self.update()

    def say(self, message: str) -> None:
        self.slice = self.image = None
        self.message = message
        self.update()

    def redraw(self) -> None:
        if self.slice:
            self.image = picture(self.slice, *(self.window or (self.slice.centre, self.slice.width)))
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(theme.current().film))
        painter.setPen(QColor("#b9cad3"))
        if self.image is None or self.image.isNull():
            painter.drawText(self.rect().adjusted(20, 20, -20, -20), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)
            return
        size = QSize(self.image.width(), max(1, round(self.image.height() * (self.slice.aspect if self.slice else 1))))
        size.scale(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        area = QRectF((self.width() - size.width()) / 2, (self.height() - size.height()) / 2, size.width(), size.height())
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(area, self.image)
        if self.corner:
            box = painter.fontMetrics().boundingRect(self.corner).adjusted(-6, -4, 6, 4)
            box.moveBottomLeft(self.rect().bottomLeft() + QPointF(8, -8).toPoint())
            painter.fillRect(box, QColor(5, 9, 12, 190))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, self.corner)

    def wheelEvent(self, event) -> None:
        self.wheel += event.angleDelta().y()
        steps, self.wheel = int(self.wheel / 120), self.wheel - 120 * int(self.wheel / 120)  # trackpads send small steps
        if steps:
            self.turned.emit(steps)

    def mousePressEvent(self, event) -> None:
        self.grabbed = event.position()

    def mouseMoveEvent(self, event) -> None:
        if self.grabbed is None or not self.slice or self.slice.colour:
            return
        moved, self.grabbed = event.position() - self.grabbed, event.position()
        centre, width = self.window or (self.slice.centre, self.slice.width)
        pace = self.slice.width / 250
        self.window = centre - moved.y() * pace, max(pace, width + moved.x() * pace)
        self.redraw()

    def mouseReleaseEvent(self, event) -> None:
        self.grabbed = None

    def mouseDoubleClickEvent(self, event) -> None:
        self.window = None
        self.redraw()


class Details(QFrame):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("side")
        self.item: Series | Photo | None = None
        self.frames: list[tuple[str, int]] = []
        self.index = 0
        self.slices = Loader(keep=200)
        self.photos = Loader(keep=12)
        self.slices.ready.connect(self.loaded)
        self.photos.ready.connect(self.loaded)

        self.picture = Picture()
        self.picture.turned.connect(lambda steps: self.strip.go(self.strip.index + steps))
        self.strip = SliceStrip()
        self.strip.moved.connect(self.go)
        self.title = label(role="heading")
        self.findings = QVBoxLayout()
        self.findings.setSpacing(4)
        self.facts = QFormLayout()
        self.facts.setHorizontalSpacing(16)
        self.facts.setVerticalSpacing(5)
        self.facts.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self.facts.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.values = label()
        self.more = QPushButton("Show all fields in this file")
        self.more.setProperty("role", "link")
        self.more.setCursor(Qt.CursorShape.PointingHandCursor)
        self.more.clicked.connect(self.show_all_fields)

        below = QWidget()
        text = QVBoxLayout(below)
        text.setContentsMargins(16, 10, 16, 14)
        text.setSpacing(10)
        text.addWidget(self.title)
        text.addLayout(self.findings)
        text.addLayout(self.facts)
        text.addWidget(self.more, 0, Qt.AlignmentFlag.AlignLeft)
        text.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(below)
        scroll.viewport().setAutoFillBackground(False)
        below.setAutoFillBackground(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.picture, 3)
        layout.addWidget(self.strip)
        layout.addWidget(scroll, 2)
        self.setMinimumWidth(340)
        self.show_nothing()

    # ---- what is shown

    def show_nothing(self, text: str = "Select a row to see the images.") -> None:
        self.item, self.frames = None, []
        self.picture.corner = ""
        self.picture.say(text)
        self.strip.hide()
        self.more.hide()
        self.fill("", [], [])

    def show_series(self, series: Series) -> None:
        if series is self.item:
            return
        self.item, self.frames = series, frames_of(series.images)
        self.picture.window = None
        s = series.get
        spacing = " x ".join(f"{v:.3g}" for v in floats(s("PixelSpacing")))
        facts = [
            ("Patient", ", ".join(filter(None, (series.patient, s("PatientName").replace("^", " ").strip())))),
            ("Born, sex", ", ".join(filter(None, (nice_date(s("PatientBirthDate")), s("PatientSex"))))),
            ("Study", " ".join(filter(None, (series.date, s("StudyDescription"))))),
            ("Scanner", " ".join(filter(None, (s("Manufacturer"), s("ManufacturerModelName"))))),
            ("Field", f"{floats(s('MagneticFieldStrength'))[0]:g} T" if floats(s("MagneticFieldStrength")) else ""),
            ("TR, TE", f"{s('RepetitionTime')} ms, {s('EchoTime')} ms" if s("EchoTime") else ""),
            ("Tube voltage", f"{floats(s('KVP'))[0]:g} kV" if floats(s("KVP")) else ""),
            ("Contrast agent", s("ContrastBolusAgent")),
            ("Image", f"{s('Columns')} x {s('Rows')} pixels" if s("Rows") else ""),
            ("Pixel size", f"{spacing} mm" if spacing else ""),
            ("Slice thickness", f"{floats(s('SliceThickness'))[0]:.3g} mm" if floats(s("SliceThickness")) else ""),
            ("Size", f"{human_size(series.size)} in {plural(len(series.images), 'file')}"),
        ]
        self.fill(series.name, series.findings, facts)
        self.more.show()
        middle = len(self.frames) // 2
        self.strip.show_series(series, len(self.frames), middle)
        if self.frames:
            self.go(middle)
        else:
            self.picture.corner = ""
            self.picture.say("This file contains no image.")

    def show_photo(self, photo: Photo) -> None:
        if photo is self.item:
            return
        self.item, self.frames = photo, []
        place = f"{photo.latitude:.5f}, {photo.longitude:.5f}" if photo.latitude is not None else ""
        info = photo.info
        facts = [
            ("Taken", photo.taken.replace("T", " ") or "Not stored by the camera"),
            ("File changed", photo.file_date.replace("T", " ")),
            ("Camera", photo.camera),
            ("Lens", info.get("Lens", "")),
            ("Settings", ", ".join(filter(None, (info.get(k, "") for k in ("Exposure", "Aperture", "Focal length"))))),
            ("ISO", info.get("ISO", "")),
            ("Location", place),
            ("Author", info.get("Artist", "")),
            ("Keywords", info.get("Keywords", "")),
            ("Description", info.get("Description", "")),
            ("Edited with", info.get("Software", "")),
            ("Image", f"{photo.width} x {photo.height} pixels, {photo.format}, {human_size(photo.size)}"),
            ("File", photo.path),
        ]
        self.fill(photo.path.replace("\\", "/").rsplit("/", 1)[-1], photo.findings, facts)
        self.more.hide()
        self.strip.hide()
        self.picture.corner = ""
        self.picture.say("")
        self.photos.drop_waiting()
        known = self.photos.get(photo.path, load_photo, photo.path, QSize(1600, 1600))
        if known is not None:
            self.loaded(photo.path, known)

    def fill(self, title: str, findings, facts) -> None:
        self.title.setText(title)
        while self.findings.count():
            self.findings.takeAt(0).widget().deleteLater()
        for finding in findings:
            self.findings.addWidget(label(finding.text, finding.level))
        while self.facts.rowCount():
            self.facts.removeRow(0)
        for name, value in facts:
            if value:
                shown = label(value)
                shown.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                self.facts.addRow(label(name, "quiet", wrap=False), shown)
        self.values = label()
        if isinstance(self.item, Series) and self.frames:
            self.facts.addRow(label("Pixel values", "quiet", wrap=False), self.values)

    # ---- slices

    def go(self, index: int) -> None:
        self.index = index
        self.slices.drop_waiting()
        key = self.frames[index]
        known = self.slices.get(key, load_slice, *key, priority=2)
        if known is not None:
            self.loaded(key, known)
        for near in (index + 1, index - 1, index + 2):  # the next ones are read ahead
            if 0 <= near < len(self.frames):
                self.slices.get(self.frames[near], load_slice, *self.frames[near])

    def loaded(self, key, result) -> None:
        if isinstance(self.item, Photo):
            if key == self.item.path:
                if isinstance(result, Exception):
                    self.picture.say("This photo cannot be displayed.")
                else:
                    self.picture.show_image(result)
        elif self.frames and key == self.frames[self.index]:
            total = len(self.frames)
            self.picture.corner = f"{self.index + 1} of {total}" if total > 1 else ""
            if isinstance(result, Exception):
                self.values.setText("")
                self.picture.say(f"This image cannot be displayed.\n{str(result).splitlines()[0][:160] if str(result) else ''}")
            else:
                self.picture.show_slice(result)
                self.values.setText(result.summary())

    def show_all_fields(self) -> None:
        if isinstance(self.item, Series):
            path = self.frames[self.index][0] if self.frames else self.item.first.path
            Fields(path, self).exec()

    def close_loaders(self) -> None:
        self.slices.close()
        self.photos.close()


class Fields(QDialog):
    """Every field of one DICOM file, with a search box."""

    def __init__(self, path: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("All fields")
        self.resize(780, 620)
        self.model = QStandardItemModel(0, 3)
        self.model.setHorizontalHeaderLabels(["Field", "Number", "Value"])
        for row in all_fields(path):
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
        layout.addWidget(label(path, "quiet"))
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
