"""The things scantidy talks about: images, series, photos and the problems found in them."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from scantidy.config import KINDS

PROBLEM, NOTE = "problem", "note"

VOLUME_FILES = ("NIfTI", "NRRD", "MetaImage")  # one file, one volume


@dataclass(slots=True, frozen=True)
class Finding:
    """One thing the user should know about a series or photo, in plain words."""

    code: str
    text: str
    level: str = PROBLEM


@dataclass(slots=True)
class Image:
    """One DICOM file."""

    path: str
    size: int
    uid: str
    number: int | None
    position: tuple[float, float, float] | None
    tags: dict[str, str]
    print_: str = ""  # quick fingerprint of the pixels; empty when they are blank or absent
    damaged: str = ""
    offsets: list[float] = field(default_factory=list)  # slice positions inside one multi-frame file

    def get(self, keyword: str) -> str:
        return self.tags.get(keyword, "")


@dataclass(slots=True)
class Series:
    """Images that belong together, in the order they lie in the body."""

    uid: str
    images: list[Image]
    copies: list[Image] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    offsets: list[float] = field(default_factory=list)  # mm along the scan axis, one per distinct position
    gaps: list[tuple[float, float]] = field(default_factory=list)
    masks: list[Series] = field(default_factory=list, repr=False)  # segmentations drawn on this scan
    scan: Series | None = field(default=None, repr=False)  # for a segmentation: the scan it was drawn on

    @property
    def first(self) -> Image:
        return self.images[0]

    def get(self, keyword: str) -> str:
        return self.first.get(keyword)

    @property
    def patient(self) -> str:
        return self.get("PatientID")

    @property
    def modality(self) -> str:
        return self.get("Modality")

    @property
    def is_volume(self) -> bool:
        return self.modality in VOLUME_FILES

    @property
    def is_mask(self) -> bool:
        return bool(self.get("Structures"))

    @property
    def kind(self) -> str:
        """The modality in plain words."""
        if self.is_volume and self.is_mask:
            return f"{self.modality} mask"
        return KINDS.get(self.modality, self.modality) or "No type"

    @property
    def name(self) -> str:
        return self.get("SeriesDescription") or self.get("ProtocolName") or "Unnamed series"

    @property
    def date(self) -> str:
        return nice_date(self.get("StudyDate"))

    @property
    def body_part(self) -> str:
        return self.get("BodyPartExamined").strip().capitalize()

    @property
    def size(self) -> int:
        return sum(i.size for i in self.images)

    @property
    def frames(self) -> int:
        return sum(int(i.get("NumberOfFrames") or 1) for i in self.images)

    @property
    def paths(self) -> list[str]:
        return [i.path for i in self.images]

    def search_text(self) -> str:
        keys = (
            "PatientID PatientName Modality BodyPartExamined SeriesDescription ProtocolName StudyDescription "
            "Manufacturer ManufacturerModelName StudyDate SeriesNumber ContrastBolusAgent Structures"
        )
        words = [self.get(k) for k in keys.split()] + [self.kind]
        words.append(self.first.path if self.is_volume else "")
        return " ".join([*words, self.date, *(f.text for f in self.findings), self.first.path]).casefold()


@dataclass(slots=True)
class Photo:
    path: str
    size: int
    format: str
    width: int = 0
    height: int = 0
    taken: str = ""  # ISO date and time from the camera; empty when the photo carries none
    file_date: str = ""
    latitude: float | None = None
    longitude: float | None = None
    info: dict[str, str] = field(default_factory=dict)
    damaged: str = ""
    patient: str = ""  # only if a folder or file name states it clearly
    digest: str = ""  # filled only for files that share their size with another file
    findings: list[Finding] = field(default_factory=list)

    @property
    def camera(self) -> str:
        make, model = self.info.get("Make", ""), self.info.get("Model", "")
        return model if model.casefold().startswith(make.casefold()) else f"{make} {model}".strip()

    @property
    def year(self) -> str:
        return self.taken[:4]

    def search_text(self) -> str:
        place = "location gps" if self.latitude is not None else ""
        month = ""
        if self.taken:
            month = datetime.fromisoformat(self.taken).strftime("%B %b")
        parts = [self.path, self.format, self.taken, month, place, *self.info.values()]
        return " ".join([*parts, *(f.text for f in self.findings)]).casefold()


Record = Image | Photo | tuple[str, str] | None


@dataclass(slots=True)
class Library:
    """Everything found in one folder."""

    root: str
    series: list[Series] = field(default_factory=list)
    photos: list[Photo] = field(default_factory=list)
    unreadable: list[tuple[str, str]] = field(default_factory=list)  # path, reason
    other_files: int = 0
    seconds: float = 0.0
    reused: int = 0
    stopped: bool = False
    people: dict[str, str] = field(default_factory=dict)  # patient ID in small letters -> the ID used for this person everywhere
    people_from: list[str] = field(default_factory=list)  # the tables in the folder that said so
    facts: list[Any] = field(default_factory=list, repr=False)  # what tables in the folder say about the patients
    decisions: Any = field(default=None, repr=False)  # what somebody decided about patients: keep or skip
    has: Any = field(default=None, repr=False)  # who has which kinds of images; counted when first needed
    fields: dict[int, Any] = field(default_factory=dict, repr=False)  # DICOM fields read later, because somebody asked

    def person(self, item: Series | Photo) -> str:
        """The patient. One name for everyone who has several IDs, as when scans and slides come from two archives."""
        return self.people.get(item.patient.casefold(), item.patient)

    def ids_of_people(self) -> dict[str, tuple[str, ...]]:
        """ID in small letters -> everything this person is called, the common name first. Only people whom a table joined."""
        called: dict[str, dict[str, None]] = {}
        for item in self.items:
            if item.patient.casefold() in self.people:
                called.setdefault(self.person(item), {})[item.patient] = None
        return {number: tuple(dict.fromkeys([person, *called.get(person, ())])) for number, person in self.people.items()}

    def other_ids(self, item: Series | Photo) -> list[str]:
        return [i for i in self.ids_of_people().get(item.patient.casefold(), ()) if i.casefold() != item.patient.casefold()]

    @property
    def items(self) -> list[Series | Photo]:
        return [*self.series, *self.photos]

    @property
    def patient_count(self) -> int:
        return len({self.person(s) for s in self.series} - {""})

    @property
    def image_count(self) -> int:
        return sum(len(s.images) + len(s.copies) for s in self.series)


def nice_date(value: str) -> str:
    """20240131 -> 2024-01-31. Anything that is not a date comes back empty."""
    try:
        return datetime.strptime(value.strip()[:8], "%Y%m%d").strftime("%Y-%m-%d")
    except ValueError:
        return ""


def matches(text: str, query: str) -> bool:
    """True when every word of the query occurs in the text."""
    return all(word in text for word in query.casefold().split())


def human_size(size: float) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if size < 1000:
            return f"{size:.0f} {unit}" if unit in ("bytes", "KB") else f"{size:.1f} {unit}"
        size /= 1000
    return f"{size:.1f} TB"


def plural(count: int, one: str, many: str = "") -> str:
    return f"{count:,} {one if count == 1 else many or one + 's'}"


def as_dict(record: Any) -> dict[str, Any]:
    return {name: getattr(record, name) for name in record.__slots__ if name != "findings"}
