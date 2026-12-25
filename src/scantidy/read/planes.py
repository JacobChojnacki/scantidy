"""Where a slice lies in the patient. With this, a segmentation can be laid over any scan of the same body."""

from __future__ import annotations

import warnings

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pydicom

from scantidy.geometry import floats
from scantidy.read.header import text
from scantidy.read.volumes import Grid, is_volume, load_volume, shown_axes


@dataclass(frozen=True, slots=True, eq=False)
class Plane:
    """One slice in patient coordinates (DICOM: x to the left, y to the back, z to the head; mm)."""

    origin: np.ndarray  # centre of the first pixel
    right: np.ndarray  # step from one column to the next
    down: np.ndarray  # step from one row to the next
    shape: tuple[int, int]  # rows, columns

    @property
    def normal(self) -> np.ndarray:
        n = np.cross(self.right, self.down)
        return n / max(1e-9, float(np.linalg.norm(n)))

    def corners(self) -> np.ndarray:
        rows, columns = self.shape
        return np.array([self.origin + r * self.down + c * self.right for r in (0, rows - 1) for c in (0, columns - 1)])

    def pixels(self, points: np.ndarray) -> np.ndarray:
        """(column, row) of points in patient coordinates, as fractions of pixels."""
        moved = points - self.origin
        return np.stack([moved @ self.right / (self.right @ self.right), moved @ self.down / (self.down @ self.down)], axis=1)


def plane_of(path: str, frame: int = 0) -> Plane | None:
    """The plane of one shown image, or None when the file does not say where it lies."""
    if is_volume(path):
        return plane_of_volume(load_volume(path)[1], frame)
    planes = _planes(path)
    return planes[min(frame, len(planes) - 1)] if planes else None


def plane_of_volume(grid: Grid, index: int) -> Plane:
    """The slice that `volumes.load_slice` shows under this number."""
    (across, x), (down, y), (through, z) = shown_axes(grid)
    affine = np.diag([-1, -1, 1, 1]) @ grid.affine  # NIfTI counts to the right and front, DICOM to the left and back
    steps = affine[:3, :3]
    columns, rows, slices = (grid.shape[axis] for axis in (across, down, through))
    start = affine[:3, 3] + steps[:, through] * (index if z > 0 else slices - 1 - index)
    start = start + steps[:, down] * (rows - 1 if y > 0 else 0) + steps[:, across] * (columns - 1 if x > 0 else 0)
    return Plane(start, steps[:, across] * -x, steps[:, down] * -y, (rows, columns))


FIELDS = (
    "Rows Columns PixelSpacing ImagePositionPatient ImageOrientationPatient GridFrameOffsetVector "
    "SharedFunctionalGroupsSequence PerFrameFunctionalGroupsSequence"
).split()


@lru_cache(maxsize=4096)
def _planes(path: str) -> list[Plane]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = pydicom.dcmread(path, stop_before_pixels=True, force=True, specific_tags=FIELDS)
        return planes_in(dataset)


def planes_in(dataset: pydicom.Dataset) -> list[Plane]:
    """The planes of all frames of a DICOM file; empty when one is unknown."""
    shape = (int(dataset.get("Rows") or 0), int(dataset.get("Columns") or 0))
    frames = list(dataset.get("PerFrameFunctionalGroupsSequence") or [])
    if not frames:
        position, orientation, spacing = (text(dataset, k) for k in ("ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing"))
        first = plane_from(position, orientation, spacing, shape)
        if not first:
            return []
        offsets = floats(text(dataset, "GridFrameOffsetVector")) or [0.0]  # radiation dose
        relative = offsets[0] == 0
        return [Plane(first.origin + first.normal * (o if relative else o - offsets[0]), first.right, first.down, shape) for o in offsets]
    shared = (dataset.get("SharedFunctionalGroupsSequence") or [None])[0]
    planes = []
    for frame in frames:
        found = [
            in_groups(frame, shared, group, keyword)
            for group, keyword in (
                ("PlanePositionSequence", "ImagePositionPatient"),
                ("PlaneOrientationSequence", "ImageOrientationPatient"),
                ("PixelMeasuresSequence", "PixelSpacing"),
            )
        ]
        if not (plane := plane_from(found[0], found[1], found[2], shape)):
            return []
        planes.append(plane)
    return planes


def in_groups(frame, shared, group: str, keyword: str) -> str:
    """A value that is stored for this frame, or else once for all frames."""
    for place in (frame, shared):
        if place is not None and (inner := place.get(group)) and (value := text(inner[0], keyword)):
            return value
    return ""


def plane_from(position: str, orientation: str, spacing: str, shape: tuple[int, int]) -> Plane | None:
    p, o, s = floats(position), floats(orientation), floats(spacing)
    if len(p) != 3 or len(o) != 6 or len(s) != 2 or min(s) <= 0:
        return None
    return Plane(np.array(p), np.array(o[:3]) * s[1], np.array(o[3:]) * s[0], shape)
