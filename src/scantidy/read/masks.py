"""Segmentations: DICOM SEG, contours from radiotherapy (RTSTRUCT), and label volumes.

Whatever the format, a mask answers one question: which pixels of this plane belong to which structure.
"""

from __future__ import annotations

import os
import warnings

from abc import ABC, abstractmethod
from collections import defaultdict
from functools import lru_cache
from statistics import median

import numpy as np
import pydicom

from scantidy.read.header import open_dicom, text
from scantidy.read.labels import Structure, colour_of, tags_for
from scantidy.read.planes import Plane, planes_in
from scantidy.read.volumes import is_volume, load_volume

SEGMENTATION = "1.2.840.10008.5.1.4.1.1.66.4"
LABEL_MAP = "1.2.840.10008.5.1.4.1.1.66.7"
CONTOURS = "1.2.840.10008.5.1.4.1.1.481.3"
MASKS = (SEGMENTATION, LABEL_MAP, CONTOURS)


Crop = tuple[int, int, np.ndarray]  # first row, first column, marked pixels


class Mask(ABC):
    @abstractmethod
    def crops(self, plane: Plane) -> dict[int, Crop]:
        """Structure number -> marked pixels of this plane, cut to where they are; only structures that occur there."""

    def on(self, plane: Plane) -> dict[int, np.ndarray]:
        """The same as full pictures (rows x columns)."""
        found = {}
        for number, (row, column, area) in self.crops(plane).items():
            found[number] = np.zeros(plane.shape, bool)
            found[number][row : row + area.shape[0], column : column + area.shape[1]] = area
        return found


class VoxelMask(Mask):
    """Label volumes. Structures that overlap lie in separate layers."""

    def __init__(self, layers: list[np.ndarray], affine: np.ndarray) -> None:
        self.layers, self.affine = layers, affine  # voxel to patient (LPS)
        self.back = np.linalg.inv(affine)

    def crops(self, plane: Plane) -> dict[int, Crop]:
        rows, columns = plane.shape
        # The index changes linearly along rows and columns, so three small sums replace a matrix product per pixel.
        start = self.back[:3, :3] @ plane.origin + self.back[:3, 3]
        right, down = self.back[:3, :3] @ plane.right, self.back[:3, :3] @ plane.down
        place, inside = [], np.ones((rows, columns), bool)
        for axis in range(3):
            index = np.floor(start[axis] + 0.5 + 1e-4 + np.arange(columns) * right[axis] + (np.arange(rows) * down[axis])[:, None])
            inside &= (index >= 0) & (index < self.layers[0].shape[axis])
            place.append(index)
        if not inside.any():
            return {}
        at = tuple(p[inside].astype(np.intp) for p in place)
        found = {}
        for layer in self.layers:
            values = layer[at]
            if not values.any():
                continue
            picture = np.zeros((rows, columns), layer.dtype)
            picture[inside] = values
            for number in np.unique(values):
                if number:
                    found[int(number)] = cut(picture == number)
        return found


class ContourMask(Mask):
    """Closed curves in parallel planes, as radiotherapy stores them."""

    def __init__(self, curves: dict[int, list[np.ndarray]]) -> None:
        self.curves = curves
        self.known: dict[tuple, np.ndarray | None] = {}  # heights of the curves, per direction

    def crops(self, plane: Plane) -> dict[int, Crop]:
        normal, found = plane.normal, {}
        level = float(plane.origin @ normal)
        for number, curves in self.curves.items():
            key = (number, *np.round(normal, 6).tolist())
            if key not in self.known:
                self.known[key] = _levels(curves, tuple(normal))
            levels = self.known[key]
            if levels is None or not len(levels):
                continue  # drawn in another direction
            step = _step(levels)
            near = np.abs(levels - level)
            closest = near.min()
            if closest > step / 2 + 0.01:
                continue
            chosen = [plane.pixels(curves[i]) for i in np.flatnonzero(near <= closest + 0.01)]
            low = np.floor(np.min([c.min(axis=0) for c in chosen], axis=0)).astype(int).clip(0)
            high = np.ceil(np.max([c.max(axis=0) for c in chosen], axis=0)).astype(int) + 1
            columns, rows = min(high[0], plane.shape[1]) - low[0], min(high[1], plane.shape[0]) - low[1]
            if columns > 0 and rows > 0 and (area := fill([c - low for c in chosen], (rows, columns))).any():
                found[number] = (int(low[1]), int(low[0]), area)
        return found


def _levels(curves: list[np.ndarray], normal: tuple[float, ...]) -> np.ndarray | None:
    heights = [c @ np.array(normal) for c in curves]
    if any(float(np.ptp(h)) > 0.5 for h in heights):
        return None
    return np.array([float(h.mean()) for h in heights])


def _step(levels: np.ndarray) -> float:
    different = np.unique(np.round(levels, 1))
    return float(median(np.diff(different))) if len(different) > 1 else 3.0


def fill(curves: list[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """Pixels whose centre lies inside. A curve within another one is a hole (even-odd rule)."""
    rows, columns = shape
    turns = np.zeros((rows, columns + 1), np.int32)
    for curve in curves:
        x, y = curve[:, 0], curve[:, 1]
        x2, y2 = np.roll(x, -1), np.roll(y, -1)
        first = np.clip(np.ceil(np.minimum(y, y2)), 0, rows).astype(int)
        last = np.clip(np.ceil(np.maximum(y, y2)), 0, rows).astype(int)  # exclusive, so corners count once
        count = np.maximum(last - first, 0)
        edge = np.repeat(np.arange(len(x)), count)
        if not len(edge):
            continue
        row = first[edge] + np.arange(len(edge)) - np.repeat(np.cumsum(count) - count, count)
        cross = x[edge] + (row - y[edge]) * (x2[edge] - x[edge]) / (y2[edge] - y[edge])
        np.add.at(turns, (row, np.clip(np.ceil(cross), 0, columns).astype(int)), 1)
    return (np.cumsum(turns, axis=1)[:, :columns] % 2).astype(bool)


def cut(area: np.ndarray) -> Crop:
    rows, columns = np.flatnonzero(area.any(axis=1)), np.flatnonzero(area.any(axis=0))
    return int(rows[0]), int(columns[0]), area[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]


def stack_layers(mask: Mask, planes: list[Plane]) -> list[np.ndarray]:
    """Lay a segmentation on a whole scan (slices x rows x columns). Overlapping structures go to separate layers."""
    pieces: dict[int, list[tuple[tuple[int, slice, slice], np.ndarray]]] = defaultdict(list)
    for index, plane in enumerate(planes):
        for number, (row, column, area) in mask.crops(plane).items():
            pieces[number].append(((index, slice(row, row + area.shape[0]), slice(column, column + area.shape[1])), area))
    layers: list[np.ndarray] = []
    kind = np.uint8 if max(pieces, default=0) < 256 else np.uint16
    for number, parts in sorted(pieces.items()):
        layer = next((v for v in layers if not any(v[at][area].any() for at, area in parts)), None)
        if layer is None:
            layer = np.zeros((len(planes), *planes[0].shape), kind)
            layers.append(layer)
        for at, area in parts:
            layer[at][area] = number
    return layers


def in_layers(areas: dict[int, np.ndarray]) -> list[np.ndarray]:
    """As few label volumes as possible, so that no structure hides another."""
    layers: list[np.ndarray] = []
    kind = np.uint8 if max(areas, default=0) < 256 else np.uint16
    for number, area in areas.items():
        layer = next((v for v in layers if not v[area].any()), None)
        if layer is None:
            layer = np.zeros(area.shape, kind)
            layers.append(layer)
        layer[area] = number
    return layers


# ---- reading


@lru_cache(maxsize=4)
def _load(path: str, changed: int) -> Mask:
    if is_volume(path):
        voxels, grid = load_volume(path)
        if voxels.dtype.kind != "u":
            voxels = np.round(voxels).astype(np.uint16)
        return VoxelMask([voxels], np.diag([-1, -1, 1, 1]) @ grid.affine)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = open_dicom(path)
        if dataset.get("SOPClassUID") == CONTOURS:
            return ContourMask({number: curves for number, _, _, curves in contours_in(dataset)})
        return segments_in(dataset)


def load_mask(path: str) -> Mask:
    return _load(path, os.stat(path).st_mtime_ns)


def segments_in(dataset: pydicom.Dataset) -> VoxelMask:
    """The frames of a DICOM segmentation, stacked to volumes."""
    planes = planes_in(dataset)
    if not planes:
        raise ValueError("The segmentation does not say where it lies.")
    normal = planes[0].normal
    if any(float(p.normal @ normal) < 0.999 for p in planes):
        raise ValueError("The segmentation has slices in different directions.")
    pixels = np.asarray(dataset.pixel_array)
    pixels = pixels if pixels.ndim == 3 else pixels[None]
    levels = np.array([float(p.origin @ normal) for p in planes])
    different = np.unique(np.round(levels, 2))
    steps = np.diff(different)
    step = float(steps.min()) if len(steps) else max(1.0, thickness(dataset))
    places = np.round((levels - different[0]) / step).astype(int)
    if places.max() > 5000:
        raise ValueError("The slices of the segmentation are not evenly spaced.")
    size = (int(places.max()) + 1, *pixels.shape[1:])
    lowest = planes[int(np.argmin(levels))]
    affine = np.eye(4)
    affine[:3, :3] = np.stack([lowest.right, lowest.down, normal * step], axis=1)
    affine[:3, 3] = lowest.origin
    if str(dataset.get("SOPClassUID")) == LABEL_MAP or dataset.get("SegmentationType") == "LABELMAP":
        volume = np.zeros(size, pixels.dtype)
        volume[places] = pixels
        return VoxelMask([volume.transpose(2, 1, 0)], affine)
    if dataset.get("SegmentationType") == "FRACTIONAL":
        pixels = pixels >= 0.5 * float(dataset.get("MaximumFractionalValue") or 255)
    numbers = segment_numbers(dataset, len(planes))
    areas: dict[int, np.ndarray] = {}
    for frame, (place, number) in enumerate(zip(places, numbers)):
        areas.setdefault(number, np.zeros(size, bool))[place] |= pixels[frame] > 0
    return VoxelMask([layer.transpose(2, 1, 0) for layer in in_layers(areas)] or [np.zeros(size[::-1], np.uint8)], affine)


def thickness(dataset: pydicom.Dataset) -> float:
    shared = (dataset.get("SharedFunctionalGroupsSequence") or [None])[0]
    inner = shared.get("PixelMeasuresSequence") if shared is not None else None
    return float((inner[0].get("SliceThickness") if inner else 0) or 1.0)


def segment_numbers(dataset: pydicom.Dataset, count: int) -> list[int]:
    shared = (dataset.get("SharedFunctionalGroupsSequence") or [None])[0]
    numbers = []
    for frame in dataset.PerFrameFunctionalGroupsSequence:
        inner = frame.get("SegmentIdentificationSequence") or (shared.get("SegmentIdentificationSequence") if shared is not None else None)
        numbers.append(int(inner[0].ReferencedSegmentNumber) if inner else 1)
    return numbers[:count]


def contours_in(dataset: pydicom.Dataset) -> list[tuple[int, str, tuple[int, int, int], list[np.ndarray]]]:
    """(number, name, colour, closed curves in patient coordinates) of every structure."""
    names = {int(r.ROINumber): text(r, "ROIName") for r in dataset.get("StructureSetROISequence") or []}
    drawn: dict[int, tuple[tuple[int, int, int], list[np.ndarray]]] = {}
    for part in dataset.get("ROIContourSequence") or []:
        number = int(part.ReferencedROINumber)
        curves = []
        for contour in part.get("ContourSequence") or []:
            if not str(contour.get("ContourGeometricType") or "").startswith("CLOSED"):
                continue  # points and open lines mark no area
            points = numbers_in(contour)
            if len(points) >= 9:
                curves.append(points[: len(points) // 3 * 3].reshape(-1, 3))
        curves = without_repeats(curves)
        colour = [int(v) for v in part.get("ROIDisplayColor") or ()]
        drawn[number] = ((colour[0], colour[1], colour[2]) if len(colour) == 3 else colour_of(number), curves)
    return [(n, names.get(n) or f"Structure {n}", *drawn.get(n, (colour_of(n), []))) for n in dict.fromkeys([*names, *drawn])]


def without_repeats(curves: list[np.ndarray]) -> list[np.ndarray]:
    """Some planning systems store a curve twice. The second one must not count as a hole in the first."""
    kept: dict[tuple[int, ...], list[tuple[np.ndarray, float]]] = defaultdict(list)
    result = []
    for curve in curves:
        spot = tuple(np.round(curve.mean(axis=0) / 10).astype(int).tolist())
        box = np.concatenate([curve.min(axis=0), curve.max(axis=0)])
        around = float(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum())
        if any(np.abs(box - b).max() < 0.2 and abs(around - a) <= 0.01 * a for b, a in kept[spot]):
            continue
        kept[spot].append((box, around))
        result.append(curve)
    return result


def numbers_in(contour: pydicom.Dataset) -> np.ndarray:
    """Contour points. Read from the raw bytes, because building one object per number takes a hundred times longer."""
    element = contour.get_item("ContourData")
    value = element.value if element is not None else None
    if isinstance(value, bytes):
        numbers = np.fromstring(value.strip(b" \0").decode("ascii"), sep="\\")
        if len(numbers) == value.count(b"\\") + 1:
            return numbers
        return np.array([float(p) for p in value.strip(b" \0").split(b"\\") if p.strip()])
    return np.array([float(v) for v in value or []])


# ---- what the folder scan stores


def describe(path: str) -> dict[str, str]:
    """Tags for a DICOM segmentation: its structures with volumes, the region they cover, and the scan they belong to."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = open_dicom(path)
        if dataset.get("SOPClassUID") == CONTOURS:
            return describe_contours(dataset)
        return describe_segments(dataset)


def describe_contours(dataset: pydicom.Dataset) -> dict[str, str]:
    structures, low, high = [], np.full(3, np.inf), np.full(3, -np.inf)
    for number, name, colour, curves in contours_in(dataset):
        structures.append(Structure(number, name, colour, round(volume_of(curves), 3)))
        for curve in curves:
            low, high = np.minimum(low, curve.min(axis=0)), np.maximum(high, curve.max(axis=0))
    of = ""
    for frame in dataset.get("ReferencedFrameOfReferenceSequence") or []:
        for study in frame.get("RTReferencedStudySequence") or []:
            for series in study.get("RTReferencedSeriesSequence") or []:
                of = of or text(series, "SeriesInstanceUID")
    tags = tags_for(structures, [*low, *high] if np.isfinite(low).all() else [], of)
    frame = next((text(f, "FrameOfReferenceUID") for f in dataset.get("ReferencedFrameOfReferenceSequence") or []), "")
    if frame:
        tags["FrameOfReferenceUID"] = frame
    return tags


def volume_of(curves: list[np.ndarray]) -> float:
    """Millilitres inside the curves: area of each plane times the distance of the planes."""
    if not curves:
        return 0.0
    largest = max(curves, key=len)
    middle = largest - largest.mean(axis=0)
    normal = np.cross(middle, np.roll(middle, -1, axis=0)).sum(axis=0)
    normal = normal / max(1e-9, float(np.linalg.norm(normal)))
    axis = int(np.abs(normal).argmax())
    flat = np.eye(3)[axis] if abs(normal[axis]) > 0.99 else normal
    levels = _levels(curves, tuple(flat))
    if levels is None:
        return 0.0
    u = np.cross(flat, np.eye(3)[(axis + 1) % 3])
    u = u / np.linalg.norm(u)
    v = np.cross(flat, u)
    by_level: dict[float, list[np.ndarray]] = defaultdict(list)
    for curve, level in zip(curves, levels):
        by_level[round(float(level), 1)].append(np.stack([curve @ u, curve @ v], axis=1))
    total = 0.0
    heights = _slabs(sorted(by_level))
    for level, same in by_level.items():
        area = 0.0
        spans = [(c.min(axis=0), c.max(axis=0)) for c in same]
        for index, curve in enumerate(same):
            low, high = spans[index]
            around = [o for (a, b), o in zip(spans, same) if o is not curve and (a <= low).all() and (b >= high).all()]
            inside = sum(holds(other, curve[0]) for other in around)
            area += _area(curve) * (-1 if inside % 2 else 1)
        total += area * heights[level]
    return total / 1000


def _slabs(levels: list[float]) -> dict[float, float]:
    """How thick a slice each plane stands for: half the way to each neighbour, and as much again at the ends."""
    if len(levels) == 1:
        return {levels[0]: 3.0}
    gaps = np.diff(levels)
    usual = float(median(gaps))
    gaps = np.where(gaps > 3 * usual, usual, gaps)  # nothing drawn in between: two separate parts
    return {v: float(gaps[max(0, i - 1)] + gaps[min(i, len(gaps) - 1)]) / 2 for i, v in enumerate(levels)}


def _area(curve: np.ndarray) -> float:
    x, y = curve[:, 0], curve[:, 1]
    return abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1))) / 2


def holds(curve: np.ndarray, point: np.ndarray) -> bool:
    x, y = curve[:, 0], curve[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    crosses = (y > point[1]) != (y2 > point[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        return bool(np.count_nonzero(crosses & (point[0] < x + (point[1] - y) * (x2 - x) / (y2 - y))) % 2)


def describe_segments(dataset: pydicom.Dataset) -> dict[str, str]:
    names = {}
    for segment in dataset.get("SegmentSequence") or []:
        names[int(segment.SegmentNumber)] = text(segment, "SegmentLabel") or f"Segment {segment.SegmentNumber}"
    of = next((text(s, "SeriesInstanceUID") for s in dataset.get("ReferencedSeriesSequence") or []), "")
    sizes: dict[int, float] = {}
    box: list[float] = []
    try:
        mask = segments_in(dataset)
        ml = float(abs(np.linalg.det(mask.affine[:3, :3]))) / 1000
        for layer in mask.layers:
            counts = np.bincount(layer.ravel(order="K"))
            sizes |= {int(n): int(counts[n]) * ml for n in np.flatnonzero(counts) if n}
        box = box_of(mask)
        known = True
    except Exception:  # on microscope slides, or in a format that cannot be read: still listed by name
        known = False
    structures = [
        Structure(n, names.get(n, f"Segment {n}"), colour_of(n), round(sizes.get(n, 0.0), 3) if known else None)
        for n in sorted(names.keys() | sizes.keys())
    ]
    return tags_for(structures, box, of)


def box_of(mask: VoxelMask) -> list[float]:
    from scantidy.read.labels import box_of_voxels

    boxes = [b for layer in mask.layers if (b := box_of_voxels(layer, mask.affine))]
    if not boxes:
        return []
    return [*np.min([b[:3] for b in boxes], axis=0).tolist(), *np.max([b[3:] for b in boxes], axis=0).tolist()]
