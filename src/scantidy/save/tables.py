"""CSV files for Excel, R and Python."""

from __future__ import annotations

import csv
import os
import re

from collections.abc import Iterable
from pathlib import Path

from scantidy.config import KEYS, STATISTICS
from scantidy.fields import Fact, find_fact
from scantidy.geometry import missing_slices
from scantidy.model import Library, Photo, Series
from scantidy.read.labels import structures_of
from scantidy.save.files import Result, nothing
from scantidy.scan import Progress
from scantidy.settings import SETTINGS


def cell(value: object) -> object:
    """Text that a spreadsheet would run as a formula is stored as text."""
    if isinstance(value, str) and value[:1] in "=+-@\t\r" and value and not re.fullmatch(r"[-+]?[\d.\\eE+-]+", value):
        return "'" + value
    return value


def write_csv(path: str | os.PathLike, header: list[str], rows: Iterable[Iterable], notes: Iterable[str] = ()) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:  # the mark makes Excel read ą, è, ö
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows([cell(v) for v in row] for row in rows)
    if notes:
        Path(path).with_suffix(".txt").write_text("\n".join(notes) + "\n", encoding="utf-8")


def save_series_table(series: Iterable[Series], path: str | os.PathLike) -> None:
    fields = [k for k in KEYS if k not in ("Patient", "Modality", "BodyPartExamined", "ImagePositionPatient")]
    header = ["patient", "study date", "type", "body part", "study", "series number", "series", "images", "slices missing"]
    header += ["problems", "notes", "bytes", *fields, "folder"]
    write_csv(
        path,
        header,
        (
            [
                s.patient, s.date, s.modality, s.body_part, s.get("StudyDescription"), s.get("SeriesNumber"), s.name,
                len(s.images), missing_slices(s), " ".join(f.text for f in s.findings if f.level == "problem"),
                " ".join(f.text for f in s.findings if f.level != "problem"), s.size, *(s.get(KEYS[k]) for k in fields),
                os.path.dirname(s.first.path),
            ]
            for s in series
        ),
    )  # fmt: skip


def save_patient_table(library: Library, series: Iterable[Series], path: str | os.PathLike) -> None:
    """One row per patient: what there is, and every scanner setting that occurs."""
    people: dict[str, list[Series]] = {}
    for s in series:
        people.setdefault(library.person(s), []).append(s)

    def all_of(values: Iterable[str]) -> str:
        return "; ".join(sorted({v for v in values if v}))

    rows = (
        [
            name, all_of(s.patient for s in own if s.patient != name), all_of(s.get("PatientSex") for s in own), all_of(s.kind for s in own),
            all_of(s.date for s in own), len(own), sum(len(s.images) for s in own), *(all_of(map(setting.of, own)) for setting in SETTINGS),
            sum(f.level == "problem" for s in own for f in s.findings),
        ]
        for name, own in sorted(people.items())
    )  # fmt: skip
    header = ["patient", "other IDs", "sex", "kinds", "study dates", "series", "images", *(s.title.lower() for s in SETTINGS), "problems"]
    write_csv(path, header, rows)


def save_structure_table(series: Iterable[Series], path: str | os.PathLike) -> None:
    """One row per marked structure, with its volume."""
    header = ["patient", "segmentation", "type", "drawn on", "value", "structure", "volume (ml)", "file"]
    rows = (
        [
            s.patient,
            s.name,
            s.modality,
            s.scan.name if s.scan else "",
            v.number,
            v.name,
            "" if v.ml is None else f"{v.ml:.3f}",
            s.first.path,
        ]
        for s in series
        if s.is_mask
        for v in structures_of(s.first)
    )
    write_csv(path, header, rows)


def save_image_table(series: Iterable[Series], path: str | os.PathLike, statistics: bool = False, progress: Progress = nothing) -> None:
    """One row per DICOM file, with all fields in KEYS and optionally the pixel statistics."""
    from scantidy.dicom_metadata import pixel_statistics

    pairs = [(s, i) for s in series for i in s.images]

    def rows():
        for done, (_, image) in enumerate(pairs, 1):
            values = {"ImagePositionPatient": "\\".join(f"{v:g}" for v in image.position or ())}
            row = [image.path, *(values.get(k, image.get(k)) for k in KEYS.values()), image.number, image.uid]
            if statistics:
                found = pixel_statistics(image.path)
                row += [found.get(name, "") for name in STATISTICS]
            progress(done, len(pairs))
            yield row

    write_csv(path, ["file", *KEYS, "InstanceNumber", "SOPInstanceUID", *(STATISTICS if statistics else ())], rows())


def save_photo_table(photos: Iterable[Photo], path: str | os.PathLike) -> None:
    names = ["Artist", "Copyright", "Description", "Keywords", "Lens", "Exposure", "Aperture", "ISO", "Focal length", "Software"]
    header = ["file", "taken", "file date", "camera", "width", "height", "format", "bytes", "latitude", "longitude"]
    write_csv(
        path,
        [*header, *(n.lower() for n in names), "remarks"],
        (
            [p.path, p.taken, p.file_date, p.camera, p.width, p.height, p.format, p.size, p.latitude, p.longitude,
             *(p.info.get(n, "") for n in names), " ".join(f.text for f in p.findings)]
            for p in photos
        ),
    )  # fmt: skip


def held_back_table(result: Result, path: str | os.PathLike) -> None:
    write_csv(path, ["file", "reason"], [*result.held_back, *result.failed])


def facts_to_share(library: Library, titles: Iterable[str]) -> list[Fact]:
    """The columns that go with a copy. Dates and numbers of patients would undo what the codes are for."""
    found = []
    for title in titles:
        fact = find_fact(title, library)
        if fact is None:
            raise ValueError(f"No table in the folder has “{title}”.")
        if not fact.shareable:
            raise ValueError(
                f"“{fact.title}” holds dates, IDs or something different for nearly everybody. It would tell who the patients are."
            )
        found.append(fact)
    return found


def save_fact_table(facts: list[Fact], codes: dict[str, str], path: str | os.PathLike) -> None:
    """One row per patient, under the code. `codes`: code -> patient."""

    def said(fact: Fact, person: str) -> str:
        values = fact.about(person)
        if re.search(r"\bage\b", fact.title, re.IGNORECASE):  # above 89 a person becomes recognisable by age alone
            values = tuple("90 or older" if (fact.number(v) or 0) > 89 else v for v in values)
        return "; ".join(values)

    write_csv(
        path, ["patient", *(f.title for f in facts)], ([code, *(said(f, person) for f in facts)] for code, person in sorted(codes.items()))
    )
