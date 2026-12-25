"""Find what would cost hours later: missing slices, duplicates, mixed patients, unsafe files.

Every rule produces one plain sentence that says what is wrong. Rules never change a file.
"""

from __future__ import annotations

from scantidy.check.between import check_ends, check_patients, check_same_images, check_volumes
from scantidy.check.masks import check_masks
from scantidy.check.photos import check_photos
from scantidy.check.series import check_series
from scantidy.model import PROBLEM, Finding, Library, plural

# For lists, where there is room for a few words only. Others use their first sentence.
BRIEF = {
    "same-other-patient": "Images of two patients", "same-images": "Same images twice",
    "body-part": "Body part contradicts name", "burned-in": "Names in the image?", "two-ids": "Same person, two IDs",
    "patient-mix": "Patient ID used twice", "shared-series": "Series ID used twice", "clash": "Image ID used twice",
    "mixed-size": "Mixed image sizes", "mixed-spacing": "Mixed pixel sizes", "mixed-direction": "Mixed directions",
    "no-geometry": "No position stored", "uneven": "Uneven slice distance", "incomplete": "Incomplete volume",
    "ends": "Ends may be missing", "other-grid": "Does not fit its neighbours", "no-direction": "Left and right unknown",
    "file-missing": "Volume missing", "wrong-date": "Date looks wrong", "no-date": "No camera date", "copy": "Exact copy", "slide-label": "Photo of the label inside", "no-scale": "No pixel size stored",
    "no-patient": "No patient ID", "gap": "Slices missing", "damaged": "Damaged files", "copies": "Repeated files", "location": "Place is stored",
    "no-scan": "Mask without its scan", "off-scan": "Mask outside the scan",
    "empty": "Empty mask", "empty-part": "Some structures empty", "odd-label": "Unusual label", "no-hu": "No Hounsfield scale",
    "swapped": "Names may be swapped", "unlike": "Unlike the others",
    "mark-outside": "Marked in the background", "mirrored": "Marked on the wrong side?",
}  # fmt: skip


def brief(finding: Finding) -> str:
    return BRIEF.get(finding.code) or finding.text.split(". ")[0].split(" in ")[0].rstrip(".")


def verdict(library: Library) -> str:
    """One sentence after opening: was anything found?"""
    everything = library.items
    items = [i for i in everything if not library.decisions or library.decisions.of(library, i) is None]  # not yet decided
    if not everything and not library.unreadable:
        return ""

    def who(item) -> str | int:  # patients are what counts; whatever has none counts by itself
        return library.person(item).casefold() or id(item)

    bad = {who(i) for i in items if any(f.level == PROBLEM for f in i.findings)}
    problems = len(bad) + len(library.unreadable)
    remarks = len({who(i) for i in items if i.findings} - bad)
    if not problems and not remarks:
        done = "Checked. You have decided about everything." if library.decisions and any(i.findings for i in everything) else ""
        return done or "Checked: slices, patients, masks and copies. No problems found."
    unit = "patient" if library.patient_count else "scan"
    parts = [f"{plural(problems, unit)} with a problem"] if problems else []
    parts += [f"{remarks:,} with a remark" if problems else f"{plural(remarks, unit)} with a remark"] if remarks else []
    return f"Checked: {' and '.join(parts)}."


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
