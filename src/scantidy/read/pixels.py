"""Decode scans to plain arrays, ready to be shown or measured."""

from __future__ import annotations

import warnings

from dataclasses import dataclass
from typing import Any

import numpy as np
import pydicom

from scantidy.model import Image
from scantidy.read.header import open_dicom
from scantidy.read.slides import is_slide, open_slide, overview
from scantidy.read.volumes import is_volume, load_volume
from scantidy.read.volumes import load_slice as load_volume_slice


@dataclass(slots=True)
class Slice:
    values: np.ndarray  # rows x columns (float32), or rows x columns x 3 (uint8) in colour
    centre: float = 0.0
    width: float = 1.0
    inverted: bool = False
    aspect: float = 1.0  # height of a pixel divided by its width
    unit: str = ""
    mm: float = 0.0  # width of a pixel; 0 when unknown
    sides: tuple[str, str] = ("", "")  # what lies at the left edge and at the top: R, L, A, P, H or F
    whole: tuple[int, int] = (0, 0)  # width and height of a slide, of which `values` is a small overview

    @property
    def colour(self) -> bool:
        return self.values.ndim == 3

    def summary(self) -> str:
        if self.colour:
            return "Colour image"
        v, unit = self.values, f" {self.unit}" if self.unit else ""
        low, high, mean, spread = (readable(float(n)) for n in (v.min(), v.max(), v.mean(), v.std()))
        return f"{low} to {high}{unit}, mean {mean}, standard deviation {spread}"


def readable(value: float) -> str:
    """36,940 and not 3.694e+04; 0.0123 and not 0."""
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"


def load_slice(path: str, frame: int = 0) -> Slice:
    if is_volume(path):
        values, tall = load_volume_slice(path, frame)
        voxels, grid = load_volume(path)
        few = tuple(slice(None, None, max(1, n // 60)) for n in voxels.shape)
        low, high = (float(v) * grid.slope + grid.shift for v in np.percentile(voxels[few], (0.5, 99.8)))
        return Slice(values, float(low + high) / 2, max(1e-3, float(high - low)), aspect=tall)
    if is_slide(path):
        slide = open_slide(path)
        return Slice(overview(path), whole=(slide.width, slide.height), mm=slide.mm)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = open_dicom(path)
        frames = int(dataset.get("NumberOfFrames") or 1)
        if frames > 1:
            values = pydicom.pixels.pixel_array(dataset, index=min(frame, frames - 1))
        else:
            values = dataset.pixel_array
        kind = str(dataset.get("PhotometricInterpretation") or "")
        if kind == "PALETTE COLOR":
            values = pydicom.pixels.apply_color_lut(values, dataset)
        if values.ndim == 3:
            if values.dtype != np.uint8:
                values = (values / max(1, int(values.max())) * 255).astype(np.uint8)
            return Slice(values[..., :3], aspect=aspect(dataset))
        values = np.asarray(pydicom.pixels.apply_rescale(values, dataset), dtype=np.float32)
    centre, width = first_number(dataset.get("WindowCenter")), first_number(dataset.get("WindowWidth"))
    if centre is None or not width or width < 1:
        low, high = np.percentile(values[:: max(1, values.shape[0] // 256), :: max(1, values.shape[1] // 256)], (1, 99.5))
        centre, width = float(low + high) / 2, max(1e-3, float(high - low))
    unit = "HU" if dataset.get("Modality") == "CT" and "RescaleSlope" in dataset else ""
    return Slice(values, centre, width, kind == "MONOCHROME1", aspect(dataset), unit)


def aspect(dataset: pydicom.Dataset) -> float:
    try:
        spacing = dataset.get("PixelSpacing") or dataset.get("ImagerPixelSpacing") or dataset.get("PixelAspectRatio")
        return float(spacing[0]) / float(spacing[1])
    except (TypeError, IndexError, ValueError, ZeroDivisionError):
        return 1.0


def first_number(value: Any) -> float | None:
    try:
        return float(value[0] if isinstance(value, pydicom.multival.MultiValue) else value)
    except (TypeError, ValueError, IndexError):
        return None


def frames_of(images: list[Image]) -> list[tuple[str, int]]:
    """(file, frame) for everything that can be shown."""
    return [(i.path, f) for i in images if i.get("Rows") for f in range(int(i.get("NumberOfFrames") or 1))]


def extract_image_statistics(image: np.ndarray) -> dict[str, Any]:
    """Smallest, largest and mean value, and standard deviation."""
    return {
        "img_min": np.min(image).item(),
        "img_max": np.max(image).item(),
        "img_mean": float(np.mean(image, dtype=np.float64)),
        "img_std": float(np.std(image, dtype=np.float64)),
    }
