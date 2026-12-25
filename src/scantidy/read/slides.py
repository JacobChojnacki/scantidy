"""Microscope slides (whole-slide images): huge TIFF files with the same picture in several sizes.

Only the tiles that are looked at are read, so a slide of several gigabytes opens at once.
"""

from __future__ import annotations

import os
import re
import threading

from collections import OrderedDict
from datetime import datetime
from functools import lru_cache

import cv2
import numpy as np

from scantidy.model import Image
from scantidy.read.names import patient_from_path, stem

ENDINGS = (".svs", ".ndpi", ".scn", ".bif")
SEVERAL_FILES = (".mrxs", ".vms", ".vmu")  # not readable here
LARGE = 25_000_000  # pixels; a tiled TIFF above this is a slide and not a photo


def is_slide(path: str) -> bool:
    if path.lower().endswith(ENDINGS):
        return True
    return path.lower().endswith((".tif", ".tiff")) and _tiled_and_large(path, os.stat(path).st_mtime_ns)


@lru_cache(maxsize=1024)
def _tiled_and_large(path: str, changed: int) -> bool:
    if os.path.getsize(path) < 1_000_000:
        return False
    try:
        import tifffile

        with tifffile.TiffFile(path) as file:
            page = file.pages.first
            return bool(page.is_tiled and page.imagewidth * page.imagelength >= LARGE)
    except Exception:
        return False


def aperio_fields(description: str) -> dict[str, str]:
    return {k.strip(): v.strip() for k, _, v in (part.partition("=") for part in description.split("|")[1:])}


def side_pictures(file) -> list:
    """Pages with a photo of the glass or its label. In Aperio files these are the small, untiled pages at the end."""
    found = []
    for page in file.pages:
        words = str(page.description or "").casefold()
        if not page.is_tiled and page.index > 0 and re.search(r"\b(label|macro)\b", words):
            found.append(page)
    if not found:
        found = [s.levels[0].keyframe for s in file.series if re.search(r"(?i)label|macro|barcode", str(s.name or ""))]
    return found


def read_slide(path: str) -> Image:
    import tifffile

    with tifffile.TiffFile(path) as file:
        page = file.pages.first
        fields = aperio_fields(str(page.description or ""))
        tags = {
            "Modality": "Slide",
            "PatientID": patient_from_path(path),
            "SeriesInstanceUID": f"file:{path}",
            "SeriesDescription": stem(path),
            "Rows": str(page.imagelength),
            "Columns": str(page.imagewidth),
            "Magnification": fields.get("AppMag", ""),
            "Manufacturer": "Aperio" if file.is_svs else str(page.tags.valueof("Make") or ""),
            "PixelSpacing": pixel_size(page, fields),
            "StudyDate": scan_date(fields),
            "SlideLabel": "YES" if side_pictures(file) else "",
        }
        last = page.dataoffsets[-1] + page.databytecounts[-1] if page.dataoffsets else 0
        size = os.path.getsize(path)
        damaged = f"The file is cut short: {100 * size // last}% is present" if last > size else ""
    return Image(path, size, "", None, None, {k: v for k, v in tags.items() if v}, "", damaged)


def pixel_size(page, fields: dict[str, str]) -> str:
    """Millimetres, as in DICOM."""
    if mpp := fields.get("MPP"):
        return f"{float(mpp) / 1000:.6g}\\{float(mpp) / 1000:.6g}"
    unit = {2: 25.4, 3: 10.0}.get(int(page.tags.valueof("ResolutionUnit") or 0), 0.0)
    sizes = []
    for name in ("YResolution", "XResolution"):
        above, below = page.tags.valueof(name) or (0, 1)
        sizes.append(unit * below / above if above else 0.0)
    return "\\".join(f"{s:.6g}" for s in sizes) if all(0 < s < 0.02 for s in sizes) else ""  # 72 dpi is no measurement


def scan_date(fields: dict[str, str]) -> str:
    try:
        return datetime.strptime(fields.get("Date", ""), "%m/%d/%y").strftime("%Y%m%d")
    except ValueError:
        return ""


class Slide:
    """An open slide. `region` gives any part of it in any size."""

    def __init__(self, path: str) -> None:
        import tifffile

        self.file = tifffile.TiffFile(path)
        self.lock = threading.Lock()
        self.tiles: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        base = self.file.series[0]
        self.levels = [level.keyframe if hasattr(level, "keyframe") else level.pages[0] for level in base.levels]
        self.levels = [p for p in self.levels if p.is_tiled] or self.levels[:1]
        self.width, self.height = self.levels[0].imagewidth, self.levels[0].imagelength
        first = self.file.pages.first
        size = pixel_size(first, aperio_fields(str(first.description or "")))
        self.mm = float(size.split("\\")[1]) if size else 0.0  # per pixel of the largest size

    def region(self, x: float, y: float, width: float, height: float, wanted: int) -> np.ndarray:
        """Part of the slide as RGB. Coordinates count pixels of the largest size; `wanted` is the width of the result."""
        scale = max(width / max(1, wanted), 1e-6)
        level = max((i for i, p in enumerate(self.levels) if self.width / p.imagewidth <= scale * 1.05), default=0)
        page = self.levels[level]
        down = self.width / page.imagewidth
        left, top = max(0, int(x / down)), max(0, int(y / down))
        right = min(page.imagewidth, int(np.ceil((x + width) / down)))
        bottom = min(page.imagelength, int(np.ceil((y + height) / down)))
        if right <= left or bottom <= top:
            return np.full((1, 1, 3), 255, np.uint8)
        part = self._read(level, left, top, right, bottom)
        size = (max(1, round(wanted * (right - left) * down / width)), max(1, round(wanted * (bottom - top) * down / width)))
        return cv2.resize(part, size, interpolation=cv2.INTER_AREA if size[0] < part.shape[1] else cv2.INTER_LINEAR)

    def _read(self, level: int, left: int, top: int, right: int, bottom: int) -> np.ndarray:
        page = self.levels[level]
        if not page.is_tiled:
            with self.lock:
                return as_rgb(page.asarray()[top:bottom, left:right])
        wide, tall = page.tilewidth, page.tilelength
        across = (page.imagewidth + wide - 1) // wide
        out = np.full((bottom - top, right - left, 3), 255, np.uint8)
        for row in range(top // tall, (bottom - 1) // tall + 1):
            for column in range(left // wide, (right - 1) // wide + 1):
                tile = self._tile(level, row * across + column)
                y, x = row * tall, column * wide
                a, b, c, d = max(top, y), min(bottom, y + tile.shape[0]), max(left, x), min(right, x + tile.shape[1])
                if b > a and d > c:
                    out[a - top : b - top, c - left : d - left] = tile[a - y : b - y, c - x : d - x]
        return out

    def _tile(self, level: int, number: int) -> np.ndarray:
        with self.lock:
            if (level, number) in self.tiles:
                self.tiles.move_to_end((level, number))
                return self.tiles[level, number]
            page = self.levels[level]
            size = page.databytecounts[number]
            if size:
                self.file.filehandle.seek(page.dataoffsets[number])
                data = self.file.filehandle.read(size)
        if not size:  # scanners leave out empty tiles
            return np.full((page.tilelength, page.tilewidth, 3), 255, np.uint8)
        tile = as_rgb(np.squeeze(page.decode(data, number, jpegtables=page.jpegtables)[0], axis=0))
        with self.lock:
            self.tiles[level, number] = tile
            while len(self.tiles) > 600:
                self.tiles.popitem(last=False)
        return tile

    def close(self) -> None:
        self.file.close()


def as_rgb(values: np.ndarray) -> np.ndarray:
    values = values[..., :3] if values.ndim == 3 and values.shape[2] >= 3 else values.reshape(values.shape[:2])
    if values.dtype != np.uint8:
        values = (values / max(1, int(values.max())) * 255).astype(np.uint8)
    return values if values.ndim == 3 else np.repeat(values[..., None], 3, axis=2)


@lru_cache(maxsize=3)
def _open(path: str, changed: int) -> Slide:
    return Slide(path)


def open_slide(path: str) -> Slide:
    return _open(path, os.stat(path).st_mtime_ns)


def overview(path: str, side: int = 1600) -> np.ndarray:
    slide = open_slide(path)
    wanted = round(side * min(1.0, slide.width / slide.height))
    return slide.region(0, 0, slide.width, slide.height, min(wanted, slide.width))
