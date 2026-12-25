"""Find what would cost hours later: missing slices, duplicates, mixed patients, unsafe files.

Every rule produces one plain sentence that says what is wrong. Rules never change a file.
"""

from __future__ import annotations

from clapeg.check.between import check_ends, check_patients, check_same_images, check_volumes
from clapeg.check.masks import check_masks
from clapeg.check.photos import check_photos
from clapeg.check.series import check_series
from clapeg.model import PROBLEM, Finding, Library

# For lists, where there is room for a few words only. Others use their first sentence.
BRIEF = {
    "same-other-patient": "Same images, other patient", "same-images": "Same images, other series",
    "body-part": "Body part contradicts name", "burned-in": "May show patient details", "two-ids": "Same person, two IDs",
    "patient-mix": "Patient ID used twice", "shared-series": "Series ID used twice", "clash": "Image ID used twice",
    "mixed-size": "Mixed image sizes", "mixed-spacing": "Mixed pixel sizes", "mixed-direction": "Mixed directions",
    "no-geometry": "No position stored", "uneven": "Uneven slice distance", "incomplete": "Incomplete volume",
    "ends": "Ends may be missing", "other-grid": "Does not fit its neighbours", "no-direction": "Left and right unknown",
    "file-missing": "Volume missing", "wrong-date": "Date looks wrong", "no-date": "No camera date", "copy": "Exact copy", "slide-label": "Photo of the label inside", "no-scale": "No pixel size stored",
    "no-patient": "No patient ID", "gap": "Slices missing", "damaged": "Damaged files", "copies": "Repeated files", "location": "Shows the place",
    "no-scan": "Scan of this mask missing", "off-scan": "Mask outside the scan",
    "empty": "Empty mask", "empty-part": "Some structures empty", "odd-label": "Unusual label", "no-hu": "No Hounsfield scale",
}  # fmt: skip


def brief(finding: Finding) -> str:
    return BRIEF.get(finding.code) or finding.text.split(". ")[0].split(" in ")[0].rstrip(".")


def check_library(library: Library) -> None:
    for series in library.series:
        series.findings = check_series(series)
    check_patients(library.series)
    check_ends(library.series)
    check_volumes(library.series)
    check_masks(library.series)
    check_same_images(library.series)
    for series in library.series:
        series.findings.sort(key=lambda f: f.level != PROBLEM)
    check_photos(library.photos)
