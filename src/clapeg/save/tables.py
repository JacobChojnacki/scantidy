"""CSV files for Excel, R and Python."""

from __future__ import annotations

import csv
import os
import re

from collections.abc import Iterable
from pathlib import Path

from clapeg.config import KEYS, STATISTICS
from clapeg.geometry import missing_slices
from clapeg.model import Photo, Series
from clapeg.read.labels import structures_of
from clapeg.save.files import Result, nothing
from clapeg.scan import Progress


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
    from clapeg.dicom_metadata import pixel_statistics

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
