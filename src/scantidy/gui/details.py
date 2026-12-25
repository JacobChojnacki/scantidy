"""The right-hand side: the picture, what is wrong with it, what is marked in it, and its details."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import QBoxLayout, QCheckBox, QFormLayout, QFrame, QHBoxLayout, QLineEdit, QScrollArea, QVBoxLayout, QWidget

from scantidy.check.advice import advice
from scantidy.decisions import Decision
from scantidy.geometry import floats
from scantidy.gui.basics import DropDown, KeyButton, Sign, button, empty, label
from scantidy.gui.fields import Fields, all_fields
from scantidy.gui.picture import Picture
from scantidy.gui.pixels import Loader, load_photo
from scantidy.gui.strip import SliceStrip
from scantidy.gui.views import View, load_region, load_view, names_of, slice_with_most
from scantidy.model import Library, Photo, Series, human_size, nice_date, plural
from scantidy.read.pixels import frames_of
from scantidy.read.tables import main_facts

# Usual brightness settings for CT: centre and width in Hounsfield units.
MOST_FACTS = 5  # from tables, below the picture; the rest is one click away
WINDOWS = {"As stored in the file": None, "Soft tissue": (50, 400), "Lung": (-600, 1500), "Bone": (400, 1800), "Brain": (40, 80)}


class Decide(QFrame):
    """Keep or skip, and why. The answer to every hint: only a person can say whether it matters."""

    decided = Signal(object, str)  # True: skip, False: keep, None: undecided again; and the reason

    def __init__(self) -> None:
        super().__init__()
        self.made: Decision | None = None
        self.reason = ""  # what is offered as the reason
        self.setObjectName("bar")
        self.keep, self.skip = KeyButton("Keep", "K"), KeyButton("Skip", "X")
        self.keep.clicked.connect(lambda: self.press(False))
        self.skip.clicked.connect(lambda: self.press(True))
        self.keep.setToolTip("Looked at, and it is fine. It goes from the list on the left")
        self.about = label("", "quiet", wrap=False)
        self.why = QLineEdit()
        self.why.setPlaceholderText("Why? It is written beside every split")
        self.why.editingFinished.connect(self.explain)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.keep, 1)
        row.addWidget(self.skip, 1)
        both = QVBoxLayout(self)
        both.setContentsMargins(16, 10, 16, 14)
        both.setSpacing(7)
        both.addWidget(self.about)
        both.addWidget(self.why)
        both.addLayout(row)

    def show_decision(self, made: Decision | None, subject: str, reason: str) -> None:
        self.made, self.reason = made, reason
        what = {"patient": "this patient", "scan": "this scan", "photo": "this photo"}[subject]
        self.about.setText(f"Use {what}?" if made is None else f"You skip {what}." if made.skip else f"You keep {what}.")
        self.skip.setToolTip(f"Leave {what} out of copies, splits and training folders. The files stay as they are")
        for pressed, on in ((self.keep, made is not None and not made.skip), (self.skip, made is not None and made.skip)):
            pressed.setProperty("on", on)
            pressed.style().unpolish(pressed)
            pressed.style().polish(pressed)
        self.why.setVisible(made is not None and made.skip)
        self.why.setText(made.because if made else "")

    def press(self, skip: bool) -> None:
        """The same button again takes the decision back."""
        again = self.made is not None and self.made.skip == skip
        self.decided.emit(None if again else skip, self.reason if skip else "")

    def explain(self) -> None:
        if self.made and self.made.skip and self.why.text().strip() != self.made.because:
            self.decided.emit(True, self.why.text())


class Details(QFrame):
    enlarged = Signal(bool)

    def __init__(self) -> None:
        super().__init__()
        self.library = Library("")
        self.setObjectName("side")
        self.item: Series | Photo | None = None
        self.shown: Series | None = None  # the scan in the picture; for a segmentation, the scan it was drawn on
        self.frames: list[tuple[str, int]] = []
        self.masks: tuple[str, ...] = ()
        self.index = 0
        self.region_part: tuple[tuple, QRectF] | None = None
        self.slices, self.photos, self.regions = Loader(keep=200), Loader(keep=12), Loader(keep=12)
        self.slices.ready.connect(self.loaded)
        self.photos.ready.connect(self.loaded)
        self.regions.ready.connect(self.region_loaded)

        self.strip = SliceStrip()
        self.strip.moved.connect(self.go)
        self.picture = Picture()
        self.picture.turned.connect(lambda steps: self.strip.go(self.strip.index + steps))
        self.picture.looked_closer.connect(self.look_closer)
        self.window_choice = DropDown()
        self.window_choice.addItems(list(WINDOWS))
        self.window_choice.setAccessibleName("Brightness")
        self.window_choice.setToolTip("Brightness for one kind of tissue")
        self.window_choice.currentTextChanged.connect(lambda name: self.picture.set_window(WINDOWS[name]))
        self.enlarge = button("Enlarge")
        self.enlarge.setCheckable(True)
        self.enlarge.setToolTip("Show the picture in the whole window (Enter). Escape leads back.")
        self.enlarge.toggled.connect(self.make_large)
        self.tools = QWidget()
        row = QHBoxLayout(self.tools)
        row.setContentsMargins(16, 8, 16, 6)
        row.addWidget(self.window_choice)
        row.addStretch()
        row.addWidget(self.enlarge)

        above = QWidget()
        column = QVBoxLayout(above)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self.picture, 1)
        column.addWidget(self.strip)
        column.addWidget(self.tools)
        self.text, self.decide = self.build_text(), Decide()
        self.box = QBoxLayout(QBoxLayout.Direction.TopToBottom, self)
        self.box.setContentsMargins(0, 0, 0, 0)
        self.box.setSpacing(0)
        side = QVBoxLayout()
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(0)
        side.addWidget(self.text, 1)
        side.addWidget(self.decide)  # always at the same place, whatever there is to read
        self.side = QWidget()
        self.side.setLayout(side)
        self.box.addWidget(above, 3)
        self.box.addWidget(self.side, 2)
        self.setMinimumWidth(340)
        self.show_nothing()

    def build_text(self) -> QScrollArea:
        self.title = label(role="heading")
        self.findings = QVBoxLayout()
        self.findings.setSpacing(4)
        self.structures = QVBoxLayout()
        self.structures.setSpacing(3)
        self.facts = QFormLayout()
        self.facts.setHorizontalSpacing(16)
        self.facts.setVerticalSpacing(5)
        self.facts.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self.facts.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.values = label()
        self.more = button("Show all fields in this file", "link", self.show_all_fields)
        self.everything = button("Show everything the tables say about this patient", "link", self.show_all_known)
        below = QWidget()
        text = QVBoxLayout(below)
        text.setContentsMargins(16, 10, 16, 14)
        text.setSpacing(10)
        text.addWidget(self.title)
        text.addLayout(self.findings)
        text.addLayout(self.structures)
        text.addLayout(self.facts)
        text.addWidget(self.everything, 0, Qt.AlignmentFlag.AlignLeft)
        text.addWidget(self.more, 0, Qt.AlignmentFlag.AlignLeft)
        text.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(below)
        scroll.viewport().setAutoFillBackground(False)
        below.setAutoFillBackground(False)
        return scroll

    def make_large(self, on: bool) -> None:
        """The picture takes the whole height, and the text moves beside it."""
        self.enlarge.setText("Back to the list" if on else "Enlarge")
        self.box.setDirection(QBoxLayout.Direction.LeftToRight if on else QBoxLayout.Direction.TopToBottom)
        self.side.setMaximumWidth(360 if on else 16777215)
        self.enlarged.emit(on)

    # ---- what is shown

    def show_nothing(self, text: str = "Select a row to see the images.") -> None:
        self.item, self.shown, self.frames, self.masks = None, None, [], ()
        self.picture.corner = ""
        self.picture.say(text)
        self.strip.hide()
        self.tools.hide()
        self.more.hide()
        self.everything.hide()
        self.fill("", [], [])
        self.decide.hide()

    def show_series(self, series: Series) -> None:
        if series is self.item:
            return
        self.item = series
        shown = self.shown = series.scan or series
        self.frames = frames_of(shown.images)
        masks = [series] if series.is_mask and (series.scan or series.is_volume) else shown.masks
        self.masks = tuple(m.first.path for m in masks)
        self.picture.reset()
        self.window_choice.setVisible(shown.modality == "CT")
        self.window_choice.setCurrentIndex(0)
        self.tools.setVisible(bool(self.frames))
        own = facts_of(series, self.library.other_ids(series))
        known = self.known_about(series)
        self.fill(name_of(series), series.findings, [*own[:2], *known[:MOST_FACTS], *own[2:]])  # first the person, then the scan
        self.everything.setVisible(len(known) > MOST_FACTS)
        self.show_structures(masks)
        self.more.setVisible(not series.is_volume and series.modality != "Slide")
        start = slice_with_most(masks[0], shown, len(self.frames)) if masks else len(self.frames) // 2
        self.strip.show_series(shown, len(self.frames), start)
        if self.frames:
            self.go(start)
        else:
            self.picture.corner = ""
            self.picture.say("The scan for this segmentation is not in this folder." if series.is_mask else "This file contains no image.")

    def show_structures(self, masks: list[Series]) -> None:
        """One tick box per structure, in the colour of its outline."""
        self.picture.colours = {}
        names = names_of(masks)
        if not names:
            return
        self.structures.addWidget(label(f"Marked: {plural(len(names), 'structure')}", "quiet"))
        for key, name, colour, ml in names:
            box = QCheckBox(name + (f"  {ml:,.3g} ml" if ml and ml < 1000 else f"  {ml:,.0f} ml" if ml else ""))
            chip = QPixmap(12, 12)
            chip.fill(QColor(*colour))
            box.setIcon(QIcon(chip))
            box.setEnabled(ml != 0)
            box.setChecked(ml != 0)
            box.toggled.connect(lambda on, k=key, c=colour: self.show_structure(k, c if on else None))
            if ml != 0:
                self.picture.colours[key] = colour
            self.structures.addWidget(box)

    def show_structure(self, key: tuple[str, int], colour: tuple[int, int, int] | None) -> None:
        if colour:
            self.picture.colours[key] = colour
        else:
            self.picture.colours.pop(key, None)
        self.picture.update()

    def show_photo(self, photo: Photo) -> None:
        if photo is self.item:
            return
        self.item, self.shown, self.frames, self.masks = photo, None, [], ()
        self.picture.reset()
        self.fill(photo.path.replace("\\", "/").rsplit("/", 1)[-1], photo.findings, facts_of_photo(photo))
        self.more.hide()
        self.everything.hide()
        self.strip.hide()
        self.window_choice.hide()
        self.tools.show()
        self.picture.corner = ""
        self.picture.say("")
        self.photos.drop_waiting()
        known = self.photos.get(photo.path, load_photo, photo.path, QSize(2400, 2400))
        if known is not None:
            self.loaded(photo.path, known)

    def fill(self, title: str, findings, facts: list[tuple[str, str]]) -> None:
        self.title.setText(title)
        empty(self.findings)
        empty(self.structures)
        for finding in findings:
            line = QWidget()
            row = QHBoxLayout(line)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            row.addWidget(Sign(finding.level), 0, Qt.AlignmentFlag.AlignTop)
            row.addWidget(label(finding.text), 1)
            line.setToolTip(" ".join(advice(finding.code)))
            self.findings.addWidget(line)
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
        key = (*self.frames[index], self.masks)
        known = self.slices.get(key, load_view, *key, priority=2)
        if known is not None:
            self.loaded(key, known)
        for near in (index + 1, index - 1, index + 2):  # the next ones are read ahead
            if 0 <= near < len(self.frames):
                self.slices.get((*self.frames[near], self.masks), load_view, *self.frames[near], self.masks)

    def loaded(self, key, result) -> None:
        if isinstance(self.item, Photo):
            if key == self.item.path:
                if isinstance(result, Exception):
                    self.picture.say("This photo cannot be displayed.")
                else:
                    self.picture.show_image(result)
        elif self.frames and key == (*self.frames[self.index], self.masks):
            total = len(self.frames)
            self.picture.corner = f"{self.index + 1} of {total}" if total > 1 else ""
            if isinstance(result, Exception):
                self.values.setText("")
                self.picture.say(f"This image cannot be displayed.\n{str(result).splitlines()[0][:160] if str(result) else ''}")
            else:
                self.show_view(result)

    def show_view(self, view: View) -> None:
        self.picture.show_view(view)
        self.values.setText(view.problem or view.piece.summary())

    # ---- slides, in as much detail as the screen can show

    def look_closer(self, part: QRectF, wanted: int) -> None:
        if not self.shown or not self.picture.view:
            return
        wide, tall = self.picture.view.piece.whole
        key = (self.shown.first.path, part.x() * wide, part.y() * tall, part.width() * wide, part.height() * tall, wanted)
        self.region_part = key, part
        self.regions.drop_waiting()
        known = self.regions.get(key, load_region, *key)
        if known is not None:
            self.region_loaded(key, known)

    def region_loaded(self, key, result) -> None:
        wanted = self.region_part
        if wanted and key == wanted[0] and self.shown and self.shown.first.path == key[0] and not isinstance(result, Exception):
            self.picture.show_detail(wanted[1], result)

    def known_about(self, series: Series) -> list[tuple[str, str]]:
        """What the tables in the folder say, starting with what divides the patients into a few groups."""
        first = main_facts(self.library, most=MOST_FACTS)
        order = [*first, *(f for f in self.library.facts if f not in first)]
        return [(f.title, ", ".join(said)) for f in order if (said := f.about(self.library.person(series)))]

    def show_all_known(self) -> None:
        if isinstance(self.item, Series):
            rows = {f.title: f.source for f in self.library.facts}
            known = [(name, rows[name], value) for name, value in self.known_about(self.item)]
            Fields(self.library.person(self.item), known, ["Column", "Table", "Value"], self).exec()

    def show_all_fields(self) -> None:
        if isinstance(self.item, Series):
            inside = self.frames and self.shown is self.item
            path = self.frames[self.index][0] if inside else self.item.first.path
            Fields(path, all_fields(path), parent=self).exec()

    def close_loaders(self) -> None:
        for loader in (self.slices, self.photos, self.regions):
            loader.close()


def name_of(series: Series) -> str:
    return f"{series.kind} without a name" if series.name == "Unnamed series" else series.name


def facts_of(series: Series, others: Sequence[str] = ()) -> list[tuple[str, str]]:
    s = series.get
    spacing = " x ".join(f"{v:.3g}" for v in floats(s("PixelSpacing")))
    if series.modality == "Slide" and spacing:
        spacing = f"{floats(s('PixelSpacing'))[0] * 1000:.3g} µm"
    elif spacing:
        spacing += " mm"
    scan = series.scan
    other = f"also {' and '.join(others)}" if others else ""  # the number in another archive

    def number(keyword: str, form: str) -> str:
        values = floats(s(keyword))
        return form.format(values[0]) if values else ""

    return [
        ("Patient", ", ".join(filter(None, (series.patient, other, s("PatientName").replace("^", " ").strip())))),
        ("Born, sex", ", ".join(filter(None, (nice_date(s("PatientBirthDate")), s("PatientSex"))))),
        ("Study", " ".join(filter(None, (series.date, s("StudyDescription"))))),
        ("Drawn on", f"{scan.kind} {scan.name}" if scan else ""),
        ("Scanner", " ".join(filter(None, (s("Manufacturer"), s("ManufacturerModelName"))))),
        ("Magnification", number("Magnification", "{:g} times")),
        ("Field", number("MagneticFieldStrength", "{:g} T")),
        ("TR, TE", f"{s('RepetitionTime')} ms, {s('EchoTime')} ms" if s("EchoTime") else ""),
        ("Tube voltage", number("KVP", "{:g} kV")),
        ("Kernel", s("ConvolutionKernel").replace("\\", " ")),
        ("Contrast agent", s("ContrastBolusAgent")),
        ("Image", f"{int(s('Columns')):,} x {int(s('Rows')):,} pixels" if s("Rows") else ""),
        ("Pixel size", spacing),
        ("Slice thickness", number("SliceThickness", "{:.3g} mm")),
        ("Size", f"{human_size(series.size)} in {plural(len(series.images), 'file')}"),
    ]


def facts_of_photo(photo: Photo) -> list[tuple[str, str]]:
    info = photo.info
    return [
        ("Taken", photo.taken.replace("T", " ") or "Not stored by the camera"),
        ("File changed", photo.file_date.replace("T", " ")),
        ("Camera", photo.camera),
        ("Lens", info.get("Lens", "")),
        ("Settings", ", ".join(filter(None, (info.get(k, "") for k in ("Exposure", "Aperture", "Focal length"))))),
        ("ISO", info.get("ISO", "")),
        ("Location", f"{photo.latitude:.5f}, {photo.longitude:.5f}" if photo.latitude is not None else ""),
        ("Author", info.get("Artist", "")),
        ("Keywords", info.get("Keywords", "")),
        ("Description", info.get("Description", "")),
        ("Edited with", info.get("Software", "")),
        ("Image", f"{photo.width} x {photo.height} pixels, {photo.format}, {human_size(photo.size)}"),
        ("File", photo.path),
    ]
