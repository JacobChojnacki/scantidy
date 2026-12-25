"""Clean a microscope slide: remove the photo of its label, dates, names and serial numbers. The tissue stays bit for bit."""

from __future__ import annotations

import re
import shutil
import struct

from pathlib import Path

from scantidy.read.slides import side_pictures

# Every other field of a TIFF page says how its pixels are stored.
TEXTS = {
    269, 270, 271, 272, 285, 305, 306, 315, 316, 333, 700, 32781, 32932, 33432, 33723, 34377, 34665, 34853, 37510,
    40091, 40092, 40093, 40094, 40095, 42016, 65000, 65001, 65002, 65420, 65421, 65426, 65427, 65428,
}  # fmt: skip
KEPT_FIELDS = ("AppMag", "MPP", "OriginalWidth", "OriginalHeight")  # magnification and pixel size: training needs them
READABLE = (".svs", ".tif", ".tiff")


def cannot_clean(path: str) -> str:
    """Reason why this kind of slide cannot be cleaned; "" when it can."""
    return "" if path.lower().endswith(READABLE) else "This kind of slide cannot be cleaned yet."


def clean_slide(source: str, target: Path) -> bool:
    """Write the cleaned copy. Returns whether a photo of the label or the glass was removed."""
    import tifffile

    shutil.copyfile(source, target)
    try:
        with tifffile.TiffFile(source) as file:
            pages = list(file.pages)
            removed = side_pictures(file)
            order, wide = file.byteorder, file.is_bigtiff
            gone = {page.offset for page in removed}
            plans = [(page, page.offset in gone) for page in pages]
            changes = _changes(plans, order, wide, _links(file, pages, order, wide))
        with open(target, "r+b") as stream:
            for at, data in changes:
                stream.seek(at)
                stream.write(data)
        _check(source, target, len(pages) - len(removed))
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return bool(removed)


def _links(file, pages: list, order: str, wide: bool) -> list[tuple[int, int]]:
    """For each page: where in the file the position of the next page is written, and that position."""
    links = []
    for page in pages:
        file.filehandle.seek(page.offset)
        if wide:
            count = struct.unpack(order + "Q", file.filehandle.read(8))[0]
            at = page.offset + 8 + 20 * count
        else:
            count = struct.unpack(order + "H", file.filehandle.read(2))[0]
            at = page.offset + 2 + 12 * count
        file.filehandle.seek(at)
        links.append((at, struct.unpack(order + ("Q" if wide else "I"), file.filehandle.read(8 if wide else 4))[0]))
    return links


def _changes(plans: list, order: str, wide: bool, links: list[tuple[int, int]]) -> list[tuple[int, bytes]]:
    changes: list[tuple[int, bytes]] = []
    last_kept = None
    for number, (page, remove) in enumerate(plans):
        for tag in page.tags.values():
            if tag.code not in TEXTS or tag.valueoffset is None:
                continue
            length = tag.valuebytecount
            kept = b"" if remove else kept_text(str(tag.value)) if tag.code == 270 else b""
            changes.append((tag.valueoffset, kept[: length - 1].ljust(length, b"\0") if kept else b"\0" * length))
        if remove:
            changes += [(at, b"\0" * size) for at, size in zip(page.dataoffsets, page.databytecounts)]
        elif last_kept is not None and last_kept != number - 1:
            changes.append((links[last_kept][0], struct.pack(order + ("Q" if wide else "I"), page.offset)))
        if not remove:
            last_kept = number
    if last_kept is not None and last_kept != len(plans) - 1:
        changes.append((links[last_kept][0], b"\0" * (8 if wide else 4)))
    return changes


def kept_text(description: str) -> bytes:
    """Of an Aperio description: how the pixels are stored, magnification and pixel size. Of anything else: nothing."""
    if not description.startswith("Aperio"):
        return b""
    first, *fields = description.split("|")
    lines = [line for line in re.split(r"[\r\n]+", first) if re.search(r"^Aperio (Image|Leica)|\d+x\d+", line)]
    kept = [f for f in fields if f.partition("=")[0].strip() in KEPT_FIELDS]
    return "|".join(["\r\n".join(lines), *kept]).encode("ascii", "replace")


def _check(source: str, target: Path, pages: int) -> None:
    """Open the copy again: same pictures, nothing else."""
    import tifffile

    with tifffile.TiffFile(source) as one, tifffile.TiffFile(target) as two:
        if len(two.pages) != pages or side_pictures(two):
            raise ValueError("The slide could not be cleaned safely")
        a, b = one.pages.first, two.pages.first
        if (a.shape, a.compression, tuple(a.databytecounts)) != (b.shape, b.compression, tuple(b.databytecounts)):
            raise ValueError("The copy of the slide differs from the original")
