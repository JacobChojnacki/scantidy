"""Read the few header fields the scanner needs, quickly.

`read_quickly` handles ordinary little-endian files in one pass, about ten times faster than a full
parse. Whatever it does not understand it leaves to `read_carefully`, which uses pydicom. The tests
check that both return the same values.
"""

from __future__ import annotations

import struct
import warnings

from dataclasses import dataclass
from typing import BinaryIO

import pydicom

from pydicom.datadict import dictionary_VR, tag_for_keyword
from pydicom.multival import MultiValue

from scantidy.config import SCAN_KEYWORDS

IMPLICIT, EXPLICIT = "1.2.840.10008.1.2", "1.2.840.10008.1.2.1"
BIG_ENDIAN, DEFLATED = "1.2.840.10008.1.2.2", "1.2.840.10008.1.2.1.99"
UNDEFINED = 0xFFFFFFFF
LONG_FORM = {b"OB", b"OD", b"OF", b"OL", b"OV", b"OW", b"SQ", b"SV", b"UC", b"UN", b"UR", b"UT", b"UV"}
CHARSETS = {"": "latin-1", "ISO_IR 6": "latin-1", "ISO_IR 100": "latin-1", "ISO_IR 192": "utf-8"}
NUMBERS = {"US": "<H", "SS": "<h", "UL": "<I", "SL": "<i", "FL": "<f", "FD": "<d"}

WANTED = {}
for _keyword in (*SCAN_KEYWORDS, "SpecificCharacterSet"):
    _tag = tag_for_keyword(_keyword)
    assert _tag is not None
    WANTED[(_tag & 0xFFFF) << 16 | _tag >> 16] = (_keyword, dictionary_VR(_tag))  # as stored: group first
PIXELS = {0x00107FE0, 0x00087FE0, 0x00097FE0}


@dataclass(slots=True)
class Header:
    values: dict[str, str]
    syntax: str
    media: str = ""
    begin: int = 0  # where the pixel bytes start; 0 when there are none
    length: int = 0


def read_header(stream: BinaryIO, size: int) -> Header:
    try:
        if header := read_quickly(stream, size):
            return header
    except (struct.error, IndexError, UnicodeDecodeError, ValueError):
        pass
    stream.seek(0)
    return read_carefully(stream)


def read_quickly(stream: BinaryIO, size: int) -> Header | None:
    stream.seek(0)
    data = stream.read(65536)
    if data[128:132] != b"DICM":
        return None
    syntax, media, at = read_meta(data)
    if syntax in (BIG_ENDIAN, DEFLATED, ""):
        return None
    explicit = syntax != IMPLICIT
    found: dict[str, tuple[str, bytes]] = {}
    begin = length = 0
    base = 0  # file position of data[0]
    unpack = struct.unpack_from
    while True:
        if base + at + 8 > size:
            break
        if at + 12 > len(data):
            base += at
            stream.seek(base)
            data, at = stream.read(65536).ljust(12, b"\0"), 0  # the last field can be shorter than 12 bytes
        key = unpack("<I", data, at)[0]
        if explicit:
            vr = data[at + 4 : at + 6]
            if not vr.isalpha():
                return None
            if vr in LONG_FORM:
                count, at = unpack("<I", data, at + 8)[0], at + 12
            else:
                count, at = unpack("<H", data, at + 6)[0], at + 8
        else:
            vr, count, at = b"", unpack("<I", data, at + 4)[0], at + 8
        if key in PIXELS:
            begin, length = base + at, count
            break
        if count == UNDEFINED:
            end = skip_sequence(stream, base + at, size, explicit and vr != b"UN")
            base, at = end, 0
            stream.seek(base)
            data = stream.read(65536)
            continue
        if key in WANTED and count <= 4096:
            if at + count > len(data):
                base += at
                stream.seek(base)
                data, at = stream.read(65536), 0
            keyword, usual = WANTED[key]
            found[keyword] = (vr.decode() if vr else usual, data[at : at + count])
        at += count
        if at > len(data):  # a long field: jump over it
            base += at
            stream.seek(base)
            data, at = stream.read(65536), 0

    charset = found.pop("SpecificCharacterSet", ("CS", b""))[1].decode("ascii").strip(" \0")
    if charset not in CHARSETS and any(not raw.isascii() for _, raw in found.values()):
        return None
    if any(b"\x1b" in raw for _, raw in found.values()):
        return None
    encoding = CHARSETS.get(charset, "latin-1")
    values = {k: v for k, (vr, raw) in found.items() if (v := decode(vr, raw, encoding))}
    return Header(values, syntax, media, begin, length)


def read_meta(data: bytes) -> tuple[str, str, int]:
    """Transfer syntax, file class and where the main header starts."""
    at, syntax, media = 132, "", ""
    while data[at : at + 2] == b"\x02\x00":
        if data[at + 4 : at + 6] in LONG_FORM:
            count, begin = struct.unpack_from("<I", data, at + 8)[0], at + 12
        else:
            count, begin = struct.unpack_from("<H", data, at + 6)[0], at + 8
        if data[at + 2 : at + 4] == b"\x10\x00":
            syntax = data[begin : begin + count].decode("ascii").strip(" \0")
        elif data[at + 2 : at + 4] == b"\x02\x00":
            media = data[begin : begin + count].decode("ascii").strip(" \0")
        at = begin + count
    return syntax, media, at


def skip_sequence(stream: BinaryIO, at: int, size: int, explicit: bool) -> int:
    """Position after a sequence of unknown length."""
    while at < size:
        stream.seek(at)
        key, count = struct.unpack("<II", stream.read(8))
        at += 8
        if key == 0xE0DDFFFE:  # end of sequence
            return at
        if key != 0xE000FFFE:
            raise ValueError("not a sequence")
        at = skip_item(stream, at, size, explicit) if count == UNDEFINED else at + count
    raise ValueError("sequence without end")


def skip_item(stream: BinaryIO, at: int, size: int, explicit: bool) -> int:
    while at < size:
        stream.seek(at)
        head = stream.read(12)
        if head[:4] == b"\xfe\xff\x0d\xe0":  # end of item
            return at + 8
        vr = head[4:6]
        if not explicit:
            count, at = struct.unpack_from("<I", head, 4)[0], at + 8
        elif vr in LONG_FORM:
            count, at = struct.unpack_from("<I", head, 8)[0], at + 12
        else:
            count, at = struct.unpack_from("<H", head, 6)[0], at + 8
        at = skip_sequence(stream, at, size, explicit and vr != b"UN") if count == UNDEFINED else at + count
    raise ValueError("item without end")


def decode(vr: str, raw: bytes, encoding: str) -> str:
    if vr in NUMBERS:
        size = struct.calcsize(NUMBERS[vr])
        return "\\".join(str(v[0]) for v in struct.iter_unpack(NUMBERS[vr], raw[: len(raw) // size * size]))
    if vr in ("OB", "OW", "UN", "SQ"):
        raise ValueError("unexpected kind of value")
    return tidy(raw.decode(encoding))


def tidy(value: str) -> str:
    return "\\".join(part.strip(" \0") for part in value.split("\\")).strip()


def read_carefully(stream: BinaryIO) -> Header:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = pydicom.dcmread(stream, stop_before_pixels=True, force=True, specific_tags=list(SCAN_KEYWORDS))
    values = {k: v for k in SCAN_KEYWORDS if (v := text(dataset, k))}
    meta = getattr(dataset, "file_meta", {})
    syntax, media = (str(meta.get(k) or "") for k in ("TransferSyntaxUID", "MediaStorageSOPClassUID"))
    header = Header(values, syntax, media)
    if "Rows" in values and syntax != DEFLATED:  # after unpacking, positions have no meaning
        at, head = stream.tell(), stream.read(12)
        if len(head) >= 8:
            order = ">" if syntax == BIG_ENDIAN or head[:2] == b"\x7f\xe0" else "<"
            wide = head[4:6] in (b"OW", b"OB", b"OF", b"OD") and len(head) == 12  # else the length itself can look like letters
            header.begin = at + (12 if wide else 8)
            header.length = struct.unpack(order + "I", head[8:12] if wide else head[4:8])[0]
    return header


def text(dataset: pydicom.Dataset, keyword: str) -> str:
    """A field as clean text; "" when it is missing, empty or broken."""
    try:
        value = dataset.get(keyword)
    except Exception:
        return ""
    if value is None:
        return ""
    if isinstance(value, (MultiValue, list, tuple)):
        value = "\\".join(str(v) for v in value)
    return tidy(str(value))


def open_dicom(path: str, **options) -> pydicom.Dataset:
    """The whole file. Old files do not say how their pixels are stored; the header gives it away."""
    dataset = pydicom.dcmread(path, force=True, **options)
    if not hasattr(dataset, "file_meta"):
        dataset.file_meta = pydicom.dataset.FileMetaDataset()
    if not dataset.file_meta.get("TransferSyntaxUID"):
        implicit, little = dataset.original_encoding
        dataset.file_meta.TransferSyntaxUID = pydicom.uid.UID(IMPLICIT if implicit else EXPLICIT if little else BIG_ENDIAN)
    return dataset
