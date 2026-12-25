"""What is marked in a segmentation: names, colours, volumes and the region they cover.

The scan stores this as text with the file, so that lists, checks and tables need not open it again.
"""

from __future__ import annotations

import json
import os
import re

from dataclasses import asdict, dataclass

import numpy as np

from scantidy.model import Image
from scantidy.read.names import stem
from scantidy.read.nifti import Grid

NAMES = {"seg", "segm", "mask", "masks", "label", "labels", "labelmap", "dseg", "segmentation", "segmentations", "roi", "gt", "groundtruth"}
FOLDERS = {"labels", "labelstr", "labelsts", "labelsval", "segmentations", "masks", "segs"}
MOST = 256  # more different values than this, and it is an image

COLOURS = [
    (230, 85, 60), (70, 170, 230), (245, 190, 60), (95, 190, 110), (190, 110, 220), (240, 130, 175),
    (60, 200, 190), (200, 160, 100), (150, 150, 250), (180, 215, 70), (255, 145, 80), (120, 200, 255),
]  # fmt: skip


@dataclass(slots=True)
class Structure:
    """One marked thing: an organ, a tumour, a part of it."""

    number: int  # its value in the segmentation
    name: str
    colour: tuple[int, int, int]
    ml: float | None = None  # None when it could not be measured


def colour_of(number: int) -> tuple[int, int, int]:
    return COLOURS[(number - 1) % len(COLOURS)]


def looks_like_mask(path: str) -> bool:
    """Only the name can say it before the file is read; what is inside is then checked."""
    words = [w for w in re.split(r"[^a-z]+", stem(path).casefold()) if w]
    folder = os.path.basename(os.path.dirname(path)).casefold()
    return bool(NAMES & set(words)) or folder in FOLDERS or bool(words and re.search(r"(?<!un)mask$", words[-1]))


def structures_in(voxels: np.ndarray, grid: Grid, names: dict[int, str] | None = None) -> dict[str, str]:
    """Tags that describe a label volume. Empty when the values are not labels."""
    if voxels.dtype.kind == "f":
        part = voxels[::7, ::7, ::7]
        if not np.array_equal(part, np.round(part)):
            return {}
    values, counts = count_values(voxels)
    if len(values) > MOST or (len(values) and (values[0] < 0 or values[-1] > 65535)):
        return {}
    ml = float(abs(np.linalg.det(grid.affine[:3, :3]))) / 1000
    found = [
        Structure(int(v), (names or {}).get(int(v), f"Label {int(v)}"), colour_of(int(v)), round(int(n) * ml, 3))
        for v, n in zip(values, counts)
        if v
    ]
    return tags_for(found, box_of_voxels(voxels, np.diag([-1, -1, 1, 1]) @ grid.affine))


def count_values(voxels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if voxels.dtype.kind == "u" and voxels.dtype.itemsize <= 2:
        counts = np.bincount(voxels.ravel(order="K"))
        values = np.flatnonzero(counts)
        return values, counts[values]
    if voxels.size and voxels.dtype.kind == "i" and voxels.min() >= 0 and voxels.max() < 65536:
        return count_values(voxels.astype(np.uint16))
    return np.unique(voxels, return_counts=True)


def box_of_voxels(voxels: np.ndarray, affine: np.ndarray) -> list[float]:
    """Lowest and highest patient coordinates (LPS, mm) of everything that is not 0."""
    marked = voxels != 0
    spans = []
    for axis in range(3):
        used = np.flatnonzero(marked.any(axis=tuple(a for a in range(3) if a != axis)))
        if not len(used):
            return []
        spans.append((used[0], used[-1]))
    corners = np.array([[i, j, k, 1] for i in spans[0] for j in spans[1] for k in spans[2]]) @ affine.T
    return [*corners[:, :3].min(axis=0).tolist(), *corners[:, :3].max(axis=0).tolist()]


def tags_for(structures: list[Structure], box: list[float], of: str = "") -> dict[str, str]:
    tags = {"Structures": json.dumps([list(asdict(s).values()) for s in structures], ensure_ascii=False)}
    if box:
        tags["MarkedBox"] = " ".join(f"{v:.1f}" for v in box)
    if of:
        tags["DrawnOn"] = of
    return tags


def structures_of(image: Image) -> list[Structure]:
    return [Structure(n, name, tuple(colour), ml) for n, name, colour, ml in json.loads(image.get("Structures") or "[]")]


def is_mask(image: Image) -> bool:
    return bool(image.get("Structures"))
