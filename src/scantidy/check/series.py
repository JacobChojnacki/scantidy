"""What can be wrong inside one series."""

from __future__ import annotations

import re

from collections import Counter
from collections.abc import Callable

from scantidy.check.rules import SCREENSHOTS, VOLUMES, burned_in, multiframe, regions_in, rounded
from scantidy.geometry import missing_slices, usual_step
from scantidy.model import NOTE, PROBLEM, Finding, Series, plural


def check_series(series: Series) -> list[Finding]:
    found: list[Finding] = []
    images = series.images
    add = lambda code, text, level=PROBLEM: found.append(Finding(code, text, level))  # noqa: E731

    if damaged := [i for i in images if i.damaged]:
        add("damaged", f"{plural(len(damaged), 'file')} damaged. {damaged[0].damaged}.")
    if count := missing_slices(series):
        add("gap", f"{plural(count, 'slice')} missing in {plural(len(series.gaps), 'place')}.")
    elif len(series.offsets) >= 4 and series.modality in VOLUMES and usual_step(series.offsets) is None:
        add("uneven", "The distance between slices is not even.", NOTE)
    if series.offsets and not series.gaps and len(images) % len(series.offsets) and len(images) > len(series.offsets):
        add("incomplete", "Some positions have fewer images than others: one volume is incomplete.")

    uids = Counter(i.uid for i in images if i.uid)
    if clash := sum(n - 1 for n in uids.values() if n > 1):
        add("clash", f"{plural(clash, 'image shares', 'images share')} an ID with a different image.")
    if series.copies:
        add("copies", f"{plural(len(series.copies), 'file repeats', 'files repeat')} an image of this series.", NOTE)

    check_geometry(series, add)
    if not series.patient:
        if series.is_volume or series.modality == "Slide":
            add("no-patient", "The file name does not say which patient this is.", NOTE)
        else:
            add("no-patient", "No patient ID.")
    if text := body_part_conflict(series):
        add("body-part", text)
    if series.get("SlideLabel"):
        add("slide-label", "Contains a photo of the slide's label, which often shows the patient.", NOTE)
    if series.modality == "Slide" and not series.get("PixelSpacing"):
        add("no-scale", "The size of a pixel is not stored. Nothing can be measured in this slide.", NOTE)
    if reason := burned_in(images):
        add("burned-in", reason, NOTE)
    return found


def check_geometry(series: Series, add: Callable[..., None]) -> None:
    images = series.images
    # Doses, plans and screenshots are single pictures under one ID. Rules about slices do not apply to them.
    slices = series.modality in VOLUMES and not series.get("SOPClassUID").startswith(SCREENSHOTS)
    scout = bool(re.search(r"LOCALI[SZ]ER|SCOUT|SURVEY|PILOT", f"{series.get('ImageType')} {series.name}".upper()))
    if slices and not scout:
        if len({(i.get("Rows"), i.get("Columns")) for i in images}) > 1:
            add("mixed-size", "Images of different sizes are mixed in this series.")
        if len({i.get("PixelSpacing") for i in images}) > 1:
            add("mixed-spacing", "Images with different pixel sizes in mm are mixed in this series.")
        if len({rounded(i.get("ImageOrientationPatient")) for i in images}) > 1:
            add("mixed-direction", "Slices in different directions are mixed in this series.", NOTE)

    if slices and not scout and images[0].get("Rows") and not multiframe(images[0]):
        missing = [n for k, n in {"PixelSpacing": "pixel size", "ImageOrientationPatient": "direction"}.items() if not series.get(k)]
        if any(i.position is None for i in images):
            missing.append("slice position")
        if missing:
            add("no-geometry", f"Not stored: {', '.join(missing)}. Distances cannot be measured.")
    if slices and series.modality == "CT" and images[0].get("Rows") and not series.get("RescaleSlope") and not multiframe(images[0]):
        add("no-hu", "No scale to Hounsfield units.")


def body_part_conflict(series: Series) -> str:
    """The body part field comes from the scan protocol and is often wrong; the description knows better."""
    tag = regions_in(series.get("BodyPartExamined"))
    described = regions_in(f"{series.get('SeriesDescription')} {series.get('StudyDescription')}")
    if not tag or not described or tag & described:
        return ""
    return f"The body part field says {series.body_part.lower()}, but the description says {' and '.join(sorted(described))}."
