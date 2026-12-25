"""Everything the picture shows at once: the slice, outlines of segmentations, scale and sides. Prepared in the background."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from scantidy.model import Series
from scantidy.read.labels import structures_of
from scantidy.read.masks import load_mask
from scantidy.read.nifti import Grid
from scantidy.read.pixels import Slice, load_slice
from scantidy.read.planes import Plane, plane_of, plane_of_volume
from scantidy.read.slides import open_slide


@dataclass(slots=True)
class View:
    piece: Slice
    outlines: dict[tuple[str, int], list[np.ndarray]] = field(default_factory=dict)  # (mask file, number) -> curves in pixels
    problem: str = ""


def load_view(path: str, frame: int, masks: tuple[str, ...]) -> View:
    view = View(load_slice(path, frame))
    if view.piece.whole != (0, 0):
        return view
    try:
        plane = plane_of(path, frame)
    except Exception:  # a picture without a place can still be looked at
        plane = None
    if plane is None:
        return view
    view.piece.mm = float(np.linalg.norm(plane.right))
    view.piece.sides = side(-plane.right), side(-plane.down)
    for mask in masks:
        try:
            for number, (row, column, area) in load_mask(mask).crops(plane).items():
                view.outlines[mask, number] = outline(area, row, column)
        except Exception as error:
            view.problem = f"The segmentation cannot be shown. {str(error)[:120]}"
    return view


def side(direction: np.ndarray) -> str:
    """The letter radiologists write at the edge of a picture."""
    axis = int(np.argmax(np.abs(direction)))
    return ("L" if direction[0] > 0 else "R", "P" if direction[1] > 0 else "A", "H" if direction[2] > 0 else "F")[axis]


def outline(area: np.ndarray, row: int, column: int) -> list[np.ndarray]:
    """The border along the edges of the pixels. Drawn at three times the size, so that single pixels stay visible."""
    large = cv2.resize(np.pad(area, 1).astype(np.uint8), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    curves, _ = cv2.findContours(large, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return [(c[:, 0, :] + 0.5) / 3 - 1 + (column, row) for c in curves]


def load_region(path: str, left: float, top: float, width: float, height: float, wanted: int) -> np.ndarray:
    return open_slide(path).region(left, top, width, height, wanted)


def slice_with_most(mask: Series, scan: Series, count: int) -> int:
    """The slice of a scan that runs through the middle of what is marked, so that something is seen at once."""
    box = [float(v) for v in mask.get("MarkedBox").split()]
    if len(box) != 6 or count < 2:
        return count // 2
    middle = (np.array(box[:3]) + np.array(box[3:])) / 2
    if scan.is_volume:
        numbers = [float(v) for v in scan.get("Grid").split()]
        affine = np.vstack([np.array(numbers[3:]).reshape(3, 4), [0, 0, 0, 1]])
        zooms = tuple(float(v) for v in np.linalg.norm(affine[:3, :3], axis=0))
        grid = Grid(tuple(int(n) for n in numbers[:3]), zooms, affine)
        planes = [plane_of_volume(grid, k) for k in (0, count - 1)]
        low, high = (float(p.origin @ planes[0].normal) for p in planes)
        levels = np.linspace(low, high, count)
        return int(np.abs(levels - middle @ planes[0].normal).argmin())
    if len(scan.offsets) == count and (normal := normal_of_scan(scan)) is not None:
        return int(np.abs(np.array(scan.offsets) - middle @ normal).argmin())
    return count // 2


def normal_of_scan(scan: Series) -> np.ndarray | None:
    from scantidy.geometry import normal_of

    found = normal_of(scan.first)
    return None if found is None else np.array(found)


def names_of(masks: list[Series]) -> list[tuple[tuple[str, int], str, tuple[int, int, int], float | None]]:
    """(key, name, colour, ml) of all structures that can be shown on a scan."""
    return [((m.first.path, s.number), s.name, s.colour, s.ml) for m in masks for s in structures_of(m.first)]


__all__ = ["Plane", "View", "load_region", "load_view", "names_of", "slice_with_most"]
