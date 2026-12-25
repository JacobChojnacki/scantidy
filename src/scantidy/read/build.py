"""Turn a DICOM series into one volume with its place in the patient, ready to be saved as NIfTI.

A volume can only describe evenly spaced slices. Where slices are missing or uneven, this says so and stops:
a silently squeezed volume is worse than none.
"""

from __future__ import annotations

import warnings

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pydicom

from scantidy.geometry import floats
from scantidy.model import Image, Series
from scantidy.read.header import open_dicom
from scantidy.read.planes import Plane, in_groups, planes_in


@dataclass(eq=False)
class Volume:
    voxels: np.ndarray  # columns, rows, slices, and time points if there are several
    affine: np.ndarray  # voxel to patient; right, front, head (NIfTI)
    seconds: float = 0.0  # between time points
    suffix: str = ""  # tells several volumes of one series apart

    @property
    def zooms(self) -> tuple[float, ...]:
        """Millimetres per voxel, then seconds per time point."""
        return *(float(v) for v in np.linalg.norm(self.affine[:3, :3], axis=0)), self.seconds or 1.0

    def plane(self, index: int) -> Plane:
        """The same place as a DICOM plane, to lay segmentations on it."""
        lps = np.diag([-1, -1, 1, 1]) @ self.affine
        columns, rows = self.voxels.shape[:2]
        return Plane(lps[:3, 3] + index * lps[:3, 2], lps[:3, 0], lps[:3, 1], (rows, columns))


def build(series: Series) -> list[Volume]:
    """The volumes of a series: one, or one per echo and image type. Raises ValueError with the reason if impossible."""
    images = [i for i in series.images if i.get("Rows") and not i.damaged]
    if len(images) < len(series.images):
        raise ValueError("Some of its files are damaged.")
    if not images:
        raise ValueError("It contains no images.")
    if images[0].get("NumberOfFrames") not in ("", "0", "1"):
        return _from_frames(images, series)
    if "MOSAIC" in series.get("ImageType").upper():
        return [_from_mosaics(images, series)]
    sorts: dict[tuple[str, str], list[Image]] = defaultdict(list)
    for image in images:
        sorts[image.get("EchoTime"), image.get("ImageType")].append(image)
    volumes = []
    for number, same in enumerate(sorts.values(), 1):
        volume = _from_images(same, series)
        volume.suffix = f"_{number}" if len(sorts) > 1 else ""
        volumes.append(volume)
    return volumes


def _from_images(images: list[Image], series: Series) -> Volume:
    if any(i.position is None for i in images):
        raise ValueError("The slice positions are not stored.")
    if len({(i.get("Rows"), i.get("Columns"), i.get("PixelSpacing")) for i in images}) > 1:
        raise ValueError("It mixes images of different sizes.")
    images = sorted(images, key=lambda i: (i.number is None, i.number or 0, i.path))
    first, slices = None, []
    for image in images:
        plane, pixels = _read(image.path)
        first = first or plane
        if float(plane.normal @ first.normal) < 0.999:
            raise ValueError("It mixes slices of different directions.")
        slices.append((plane, pixels))
    return _stack(slices, floats(series.get("RepetitionTime")))


def _read(path: str) -> tuple[Plane, np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = open_dicom(path)
        planes = planes_in(dataset)
        if not planes:
            raise ValueError("The slice positions are not stored.")
        return planes[0], values_of(dataset)


def values_of(dataset: pydicom.Dataset) -> np.ndarray:
    """Pixels in real units (Hounsfield, for example). Whole numbers stay whole numbers."""
    if int(dataset.get("SamplesPerPixel") or 1) > 1:
        raise ValueError("Colour images cannot become a volume.")
    pixels = np.asarray(dataset.pixel_array)
    slope, shift = float(dataset.get("RescaleSlope") or 1), float(dataset.get("RescaleIntercept") or 0)
    if slope == 1 and shift == 0:
        return pixels
    if slope.is_integer() and shift.is_integer():
        return pixels.astype(np.int32) * int(slope) + int(shift)
    return (pixels * slope + shift).astype(np.float32)


def _from_frames(images: list[Image], series: Series) -> list[Volume]:
    """Files with many slices each; several of them are time points. Echoes and phase images become volumes of their own."""
    sorts: dict[tuple[str, str], list[tuple[Plane, np.ndarray]]] = defaultdict(list)
    for image in sorted(images, key=lambda i: (i.number is None, i.number or 0, i.path)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dataset = open_dicom(image.path)
            planes = planes_in(dataset)
            if not planes:
                raise ValueError("The slice positions are not stored.")
            pixels = values_of(dataset)
            pixels = pixels if pixels.ndim == 3 else pixels[None]
            frames = list(dataset.get("PerFrameFunctionalGroupsSequence") or []) or [None] * len(planes)
            shared = (dataset.get("SharedFunctionalGroupsSequence") or [None])[0]
            for number, (plane, frame) in enumerate(zip(planes, frames)):
                kind = in_groups(frame, shared, "MRImageFrameTypeSequence", "FrameType")
                echo = in_groups(frame, shared, "MREchoSequence", "EffectiveEchoTime")
                sorts[kind, echo].append((plane, scaled(dataset, number, pixels[number])))
    volumes = []
    for number, slices in enumerate(sorts.values(), 1):
        if any(float(plane.normal @ slices[0][0].normal) < 0.999 for plane, _ in slices):
            raise ValueError("It mixes slices of different directions.")
        volume = _stack(slices, floats(series.get("RepetitionTime")))
        volume.suffix = f"_{number}" if len(sorts) > 1 else ""
        volumes.append(volume)
    return volumes


def scaled(dataset: pydicom.Dataset, number: int, pixels: np.ndarray) -> np.ndarray:
    """Real units, where the scale is stored per frame (enhanced files) or for the whole dose."""
    if grid := dataset.get("DoseGridScaling"):
        return (pixels * float(grid)).astype(np.float32)
    frames = dataset.get("PerFrameFunctionalGroupsSequence") or []
    shared = (dataset.get("SharedFunctionalGroupsSequence") or [None])[0]
    for place in (frames[number] if number < len(frames) else None, shared):
        if place is not None and (inner := place.get("PixelValueTransformationSequence")):
            slope, shift = float(inner[0].RescaleSlope), float(inner[0].RescaleIntercept)
            return pixels if (slope, shift) == (1, 0) else (pixels * slope + shift).astype(np.float32)
    return pixels


def _stack(slices: list[tuple[Plane, np.ndarray]], repetition: list[float]) -> Volume:
    """Slices in the order they were taken. Those at the same place are time points."""
    first = slices[0][0]
    places: dict[float, list[tuple[Plane, np.ndarray]]] = defaultdict(list)
    levels = [float(plane.origin @ first.normal) for plane, _ in slices]
    for level, piece in zip(levels, slices):
        near = next((k for k in (round(level, 1), round(level + 0.05, 1), round(level - 0.05, 1)) if k in places), round(level, 1))
        places[near].append(piece)
    counts = {len(v) for v in places.values()}
    if len(counts) > 1:
        raise ValueError("Some positions have fewer images than others.")
    order = sorted(places)
    origins = np.array([places[k][0][0].origin for k in order])
    if len(order) > 1:
        step = (origins[-1] - origins[0]) / (len(order) - 1)
        off = np.linalg.norm(origins - (origins[0] + np.arange(len(order))[:, None] * step), axis=1).max()
        if off > max(0.05, 0.02 * float(np.linalg.norm(step))):
            raise ValueError("The slices are not evenly spaced, or some are missing.")
    else:
        step = first.normal * 1.0
    times = counts.pop()
    stack = np.stack([np.stack([places[k][t][1] for k in order]) for t in range(times)])  # time, slice, row, column
    voxels = smallest_type(stack).transpose(3, 2, 1, 0)
    lowest = places[order[0]][0][0]
    affine = np.eye(4)
    affine[:3, :3] = np.stack([lowest.right, lowest.down, step], axis=1)
    affine[:3, 3] = lowest.origin
    affine = np.diag([-1, -1, 1, 1]) @ affine
    return Volume(voxels if times > 1 else voxels[..., 0], affine, repetition[0] / 1000 if repetition and times > 1 else 0.0)


def smallest_type(values: np.ndarray) -> np.ndarray:
    """Whole numbers as 16 bit where they fit. All common programs read these."""
    if values.dtype.kind == "f":
        return values.astype(np.float32)
    low, high = int(values.min()), int(values.max())
    if values.dtype.itemsize == 1:
        return values
    if low >= -32768 and high <= 32767:
        return values.astype(np.int16)
    return values.astype(np.uint16) if low >= 0 and high <= 65535 else values.astype(np.int32)


def _from_mosaics(images: list[Image], series: Series) -> Volume:
    """Siemens stores all slices of one moment side by side in one image."""
    images = sorted(images, key=lambda i: (i.number is None, i.number or 0, i.path))
    moments, affine = [], None
    for image in images:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dataset = open_dicom(image.path)
            block = dataset.private_block(0x0019, "SIEMENS MR HEADER") if (0x0019, 0x0010) in dataset else None
            if block is None or 0x0A not in block:
                raise ValueError("Its slices lie side by side in one image, and their number is not stored.")
            count = _number(block[0x0A])
            side = int(np.ceil(count**0.5))
            pixels = values_of(dataset)
            rows, columns = pixels.shape[0] // side, pixels.shape[1] // side
            parts = [pixels[n // side * rows :, n % side * columns :][:rows, :columns] for n in range(count)]
            moments.append(np.stack(parts))
            if affine is None:
                plane = planes_in(dataset)[0]
                normal = _siemens_normal(dataset, plane)
                step = float(dataset.get("SpacingBetweenSlices") or dataset.get("SliceThickness") or 1)
                # The stored corner belongs to the whole mosaic, as if it were centred on the slice.
                corner = plane.origin + plane.right * (pixels.shape[1] - columns) / 2 + plane.down * (pixels.shape[0] - rows) / 2
                affine = np.eye(4)
                affine[:3, :3] = np.stack([plane.right, plane.down, normal * step], axis=1)
                affine[:3, 3] = corner
                affine = np.diag([-1, -1, 1, 1]) @ affine
    assert affine is not None
    voxels = smallest_type(np.stack(moments)).transpose(3, 2, 1, 0)
    repetition = floats(series.get("RepetitionTime"))
    return Volume(voxels if len(moments) > 1 else voxels[..., 0], affine, repetition[0] / 1000 if repetition else 0.0)


def _number(element) -> int:
    value = element.value
    return int(np.frombuffer(value, "<u2")[0]) if isinstance(value, bytes) else int(value)


def _siemens_normal(dataset: pydicom.Dataset, plane: Plane) -> np.ndarray:
    """Slices can be stacked against the usual direction; only Siemens' own header says so."""
    raw = dataset.get((0x0029, 0x1010))
    data = bytes(raw.value) if raw is not None and isinstance(raw.value, bytes) else b""
    at = data.find(b"SliceNormalVector")
    if at >= 0:
        numbers, place = [], at + 84  # name (64), count, type, syntax, ...; then values of 16 + n bytes each
        for _ in range(3):
            length = int.from_bytes(data[place : place + 4], "little")
            text = data[place + 16 : place + 16 + length].split(b"\0")[0].strip()
            numbers.append(float(text) if text else 0.0)
            place += 16 + (length + 3) // 4 * 4
        if abs(float(np.linalg.norm(numbers)) - 1) < 0.01:
            return np.array(numbers)
    return plane.normal
