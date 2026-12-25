"""What can be wrong with segmentations. Wrong labels do more harm than no labels: a model learns them."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from scantidy.geometry import floats
from scantidy.model import NOTE, Finding, Series, plural
from scantidy.read.labels import structures_of


def check_masks(all_series: list[Series]) -> None:
    masks = [s for s in all_series if s.is_mask]
    used: dict[str, Counter[int]] = defaultdict(Counter)  # name of the mask file -> how many use each label
    count: Counter[str] = Counter()
    for s in masks:
        if s.is_volume:
            count[s.name.casefold()] += 1
            used[s.name.casefold()].update(v.number for v in structures_of(s.first))
    for s in masks:
        structures = structures_of(s.first)
        sizes = [v.ml for v in structures]
        if s.scan is None:
            if s.is_volume or s.get("DrawnOn") or s.get("FrameOfReferenceUID"):
                s.findings.append(Finding("no-scan", "The scan it was drawn on is not here."))
        elif not lies_inside(s):
            s.findings.append(Finding("off-scan", "What is marked lies outside the scan."))
        if not structures or all(v == 0 for v in sizes):
            s.findings.append(Finding("empty", "Nothing is marked in it."))
        elif empty := [v.name for v in structures if v.ml == 0]:
            text = (
                f"{plural(len(empty), 'structure is', 'structures are')} empty: {', '.join(empty[:4])}{' ...' if len(empty) > 4 else ''}."
            )
            s.findings.append(Finding("empty-part", text, NOTE))
        name = s.name.casefold()
        if s.is_volume and count[name] >= 20:
            odd = [v.number for v in structures if used[name][v.number] <= 0.02 * count[name]]
            if odd:
                values = " and ".join(str(v) for v in odd[:4])
                s.findings.append(Finding("odd-label", f"Label {values} occurs in hardly any other “{s.name}”. A mistake?"))


def lies_inside(mask: Series) -> bool:
    """Does the middle of what is marked lie within the scan? True as well when that cannot be said."""
    box = [float(v) for v in mask.get("MarkedBox").split()]
    room = room_of(mask.scan) if mask.scan else None
    if len(box) != 6 or room is None:
        return True
    middle = (np.array(box[:3]) + np.array(box[3:])) / 2
    return bool(((middle >= room[0] - 1) & (middle <= room[1] + 1)).all())


def room_of(series: Series) -> tuple[np.ndarray, np.ndarray] | None:
    """Lowest and highest patient coordinates (LPS, mm) of a scan."""
    if series.is_volume:
        numbers = [float(v) for v in series.get("Grid").split()]
        shape, affine = numbers[:3], np.array(numbers[3:]).reshape(3, 4)
        corners = np.array([[i, j, k, 1] for i in (0, shape[0]) for j in (0, shape[1]) for k in (0, shape[2])]) @ affine.T
        corners = corners * (-1, -1, 1)
        return corners.min(axis=0), corners.max(axis=0)
    o, spacing = floats(series.get("ImageOrientationPatient")), floats(series.get("PixelSpacing"))
    places = [i.position for i in series.images if i.position]
    if len(o) != 6 or len(spacing) != 2 or len(places) < 2:
        return None  # a multi-frame file, or a single slice
    right = np.array(o[:3]) * spacing[1] * int(series.get("Columns"))
    down = np.array(o[3:]) * spacing[0] * int(series.get("Rows"))
    corners = np.array([np.array(p) + a + b for p in (places[0], places[-1]) for a in (0, right) for b in (0, down)])
    return corners.min(axis=0), corners.max(axis=0)
