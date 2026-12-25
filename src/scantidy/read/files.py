"""Read one file. The type is decided by the content, never by the name or extension."""

from __future__ import annotations

import os
import struct

from scantidy.config import ARCHIVES, RAW_EXTENSIONS
from scantidy.model import Record
from scantidy.read.dicom import read_dicom
from scantidy.read.nifti import is_nifti
from scantidy.read.photo import read_photo
from scantidy.read.slides import SEVERAL_FILES, is_slide, read_slide
from scantidy.read.volumes import read_volume


def read_file(path: str) -> Record:
    """Return an Image, a Photo, (path, reason) for a broken file, or None for any other file."""
    try:
        with open(path, "rb") as stream:
            head = stream.read(132)
    except OSError as error:
        return path, f"Cannot be opened: {error.strerror or error}"
    if path.lower().endswith(ARCHIVES):
        return path, "A packed folder. Unpack it first, then open the folder again"
    if path.lower().endswith(SEVERAL_FILES):
        return path, "Slides of this kind cannot be read yet"
    kind = sniff(head, path)
    try:
        if kind == "volume":
            return read_volume(path)
        if kind == "dicom":
            return read_dicom(path, declared=head[128:132] == b"DICM")
        if kind == "TIFF" and is_slide(path):
            return read_slide(path)
        if kind:
            return read_photo(path, kind)
    except Exception as error:  # a broken file must never stop the scan
        return path, f"Damaged file: {str(error)[:200] or type(error).__name__}"
    return None


def sniff(head: bytes, path: str) -> str:
    if head[128:132] == b"DICM":
        return "dicom"
    if is_nifti(path) and (head[:2] == b"\x1f\x8b" or head[:4] in (b"\x5c\x01\0\0", b"\0\0\x01\x5c", b"\x1c\x02\0\0", b"\0\0\x02\x1c")):
        return "volume"
    if head.startswith(b"NRRD0") or (path.lower().endswith((".mha", ".mhd")) and b"=" in head[:40]):
        return "volume"
    if head.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "GIF"
    if head[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+", b"IIRO", b"IIU\x00") or head.startswith(b"FUJIFILMCCD-RAW"):
        return "RAW" if os.path.splitext(path)[1].lower() in RAW_EXTENSIONS else "TIFF"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "WEBP"
    if head[4:8] == b"ftyp" and head[8:12] in (b"heic", b"heix", b"mif1", b"msf1", b"heif", b"avif"):
        return "HEIC"
    if head[4:12] == b"ftypcrx ":
        return "RAW"
    if head.startswith(b"BM") and len(head) > 26 and struct.unpack_from("<I", head, 14)[0] in (12, 40, 52, 56, 64, 108, 124):
        return "BMP"
    # Old DICOM files have no "DICM" mark and start directly with group 0008 (or 0002).
    if len(head) > 16 and head[:4] in (b"\x08\x00\x00\x00", b"\x08\x00\x01\x00", b"\x08\x00\x05\x00", b"\x08\x00\x08\x00",
                                       b"\x08\x00\x12\x00", b"\x08\x00\x16\x00", b"\x02\x00\x00\x00", b"\x02\x00\x10\x00",
                                       b"\x00\x08\x00\x00", b"\x00\x08\x00\x05", b"\x00\x08\x00\x08", b"\x00\x08\x00\x16"):  # fmt: skip
        return "dicom"
    return ""
