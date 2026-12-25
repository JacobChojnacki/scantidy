"""Read one file. The type is decided by the content, never by the name or extension."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import struct
import warnings

from datetime import UTC, datetime

import pydicom

from PIL import ExifTags, IptcImagePlugin
from PIL import Image as Pillow
from pydicom import config as pydicom_config

from clapeg.config import PER_SLICE, RAW_EXTENSIONS, SCAN_KEYWORDS, SLIDE_EXTENSIONS
from clapeg.header import BIG_ENDIAN, DEFLATED, EXPLICIT, IMPLICIT, UNDEFINED, Header, read_header, text
from clapeg.model import Image, Photo
from clapeg.nifti import is_nifti, patient_from_path, read_nifti

pydicom_config.settings.reading_validation_mode = pydicom_config.IGNORE
logging.getLogger("pydicom").setLevel(logging.ERROR)
logging.getLogger("exifread").setLevel(logging.CRITICAL)
Pillow.MAX_IMAGE_PIXELS = None  # only headers are read here; large scans are not an attack

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # HEIC photos are then listed as unreadable, with the reason
    pass

DICOMDIR = "1.2.840.10008.1.3.10"
ENHANCED = {f"1.2.840.10008.5.1.4.1.1.{n}" for n in ("2.1", "4.1", "4.4", "128.1", "130")}  # CT, MR, colour MR, PET
SHARED_KEYWORDS = tuple(k for k in SCAN_KEYWORDS if k not in PER_SLICE)
Record = Image | Photo | tuple[str, str] | None


def read_file(path: str) -> Record:
    """Return an Image, a Photo, (path, reason) for a broken file, or None for any other file."""
    try:
        with open(path, "rb") as stream:
            head = stream.read(132)
    except OSError as error:
        return path, f"Cannot be opened: {error.strerror or error}"
    if path.lower().endswith(SLIDE_EXTENSIONS):
        return path, "Microscope slides cannot be shown yet"
    kind = sniff(head, path)
    try:
        if kind == "nifti":
            return read_nifti(path)
        if kind == "dicom":
            return read_dicom(path, declared=head[128:132] == b"DICM")
        if kind:
            return read_photo(path, kind)
    except Exception as error:  # a broken file must never stop the scan
        return path, f"Damaged file: {str(error)[:200] or type(error).__name__}"
    return None


def sniff(head: bytes, path: str) -> str:
    if head[128:132] == b"DICM":
        return "dicom"
    if is_nifti(path) and (head[:2] == b"\x1f\x8b" or head[:4] in (b"\x5c\x01\0\0", b"\0\0\x01\x5c", b"\x1c\x02\0\0", b"\0\0\x02\x1c")):
        return "nifti"
    if head.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "GIF"
    if head[:4] in (b"II*\x00", b"MM\x00*", b"IIRO", b"IIU\x00") or head.startswith(b"FUJIFILMCCD-RAW"):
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


# ---------------------------------------------------------------- DICOM


def read_dicom(path: str, declared: bool = True) -> Record:
    size = os.path.getsize(path)
    with open(path, "rb") as stream:
        header = read_header(stream, size)
        values = header.values
        if DICOMDIR in (header.media, values.get("SOPClassUID")):
            return None
        if not any(k in values for k in ("SOPInstanceUID", "Modality", "Rows")):
            return (path, "Damaged file: no readable DICOM header") if declared else None
        fingerprint, damaged = check_pixels(stream, header, size)
    offsets = read_frames(path, values) if values.get("SOPClassUID") in ENHANCED else []
    numbers = floats(values.get("ImagePositionPatient", ""))
    number = values.get("InstanceNumber", "")
    return Image(
        path=path,
        size=size,
        uid=values.get("SOPInstanceUID", ""),
        number=int(number) if re.fullmatch(r"-?\d+", number) else None,
        position=tuple(numbers) if len(numbers) == 3 else None,
        tags={k: values[k] for k in SHARED_KEYWORDS if k in values},
        print_=fingerprint,
        damaged=damaged,
        offsets=offsets,
    )


def read_frames(path: str, values: dict[str, str]) -> list[float]:
    """Slice positions of an enhanced multi-frame file, in mm along the scan axis, one per frame.

    The geometry of these files is stored per frame, not in the main header. What all frames share is
    added to `values`, so that the rest of the program finds it in the usual place.
    """
    from clapeg.geometry import direction, projected

    groups = ["SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=groups)
        shared = (dataset.get(groups[0]) or [{}])[0]

        def find(frame, group: str, keyword: str) -> str:
            for place in (frame, shared):
                if place and (inner := place.get(group)):
                    if value := text(inner[0], keyword):
                        return value
            return ""

        frames = list(dataset.get(groups[1]) or [])
        directions = {find(f, "PlaneOrientationSequence", "ImageOrientationPatient") for f in frames}
        for group, keyword in (("PixelMeasuresSequence", "PixelSpacing"), ("PixelMeasuresSequence", "SliceThickness")):
            if frames and (value := find(frames[0], group, keyword)):
                values.setdefault(keyword, value)
        normal = direction(next(iter(directions))) if len(directions) == 1 else None
        if not normal:
            return []
        values.setdefault("ImageOrientationPatient", next(iter(directions)))
        places = [floats(find(f, "PlanePositionSequence", "ImagePositionPatient")) for f in frames]
    return [round(projected(p, normal), 2) for p in places] if all(len(p) == 3 for p in places) else []


def floats(value: str) -> list[float]:
    try:
        return [float(v) for v in value.split("\\")] if value else []
    except ValueError:
        return []


def check_pixels(stream, header: Header, size: int) -> tuple[str, str]:
    """Fingerprint three small blocks of the pixels and notice files that were cut short.

    Reading 6 KB instead of the whole file keeps the scan fast. Equal fingerprints are only a
    hint; `scan.same_pixels` compares the full pixels before anything is reported.
    """
    values, begin, length = header.values, header.begin, header.length
    if "Rows" not in values or header.syntax == DEFLATED:
        return "", ""
    if not begin:
        return "", "The file ends before the image"
    available = size - begin
    if length == UNDEFINED:
        length = available
    if available < length:
        return "", f"The file is cut short: {100 * available // length}% of the image is present"
    try:
        expected = int(values["Rows"]) * int(values["Columns"]) * int(values.get("BitsAllocated", 0)) // 8
        expected *= int(values.get("SamplesPerPixel", 1)) * int(values.get("NumberOfFrames", 1))
        subsampled = re.search("42[02]", values.get("PhotometricInterpretation", ""))
        if header.syntax in ("", IMPLICIT, EXPLICIT, BIG_ENDIAN) and not subsampled and length < expected:
            return "", f"The image is incomplete: {100 * length // expected}% of the pixels are present"
    except (KeyError, ValueError):
        pass
    digest = hashlib.blake2b(f"{values.get('Rows')}x{values.get('Columns')}:{length}".encode(), digest_size=12)
    varied = False
    for share in (0.35, 0.5, 0.65):
        stream.seek(begin + int(length * share))
        block = stream.read(2048)
        varied = varied or len(set(block)) > 4
        digest.update(block)
    return (digest.hexdigest() if varied else ""), ""


# ---------------------------------------------------------------- photos

EXIF_NAMES = {
    "Make": 0x010F, "Model": 0x0110, "Software": 0x0131, "Artist": 0x013B, "Copyright": 0x8298,
    "Description": 0x010E,
}  # fmt: skip
CAMERA_NAMES = {
    "Lens": 0xA434, "Exposure": 0x829A, "Aperture": 0x829D, "ISO": 0x8827, "Focal length": 0x920A,
}  # fmt: skip


def read_photo(path: str, kind: str) -> Record:
    stat = os.stat(path)
    file_date = datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds")
    photo = Photo(path=path, size=stat.st_size, format=kind, file_date=file_date)
    if kind == "RAW":
        return read_raw_photo(photo)
    if kind == "HEIC" and "HEIF" not in Pillow.registered_extensions().values():
        return path, "HEIC photos need the package pillow-heif"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with Pillow.open(path) as image:
            photo.width, photo.height = image.size
            exif = image.getexif()
            details = exif.get_ifd(ExifTags.IFD.Exif)
            photo.info = {n: v for n, t in EXIF_NAMES.items() if (v := clean(exif.get(t)))}
            photo.info |= {n: v for n, t in CAMERA_NAMES.items() if (v := clean(details.get(t)))}
            for tag in (0x9003, 0x9004):  # taken, digitised; DateTime (0x0132) is only the last edit
                if when := camera_date(details.get(tag)):
                    photo.taken = when
                    break
            photo.latitude, photo.longitude = coordinates(exif.get_ifd(ExifTags.IFD.GPSInfo))
            if words := keywords(image):
                photo.info["Keywords"] = words
            if exif.get(0x0112) in (5, 6, 7, 8):
                photo.width, photo.height = photo.height, photo.width
    if kind == "JPEG":
        photo.damaged = jpeg_is_cut_short(path)
    photo.patient = patient_from_path(path)
    prettify(photo.info)
    return photo


def read_raw_photo(photo: Photo) -> Photo:
    import exifread

    with open(photo.path, "rb") as stream:
        tags = exifread.process_file(stream, details=False)
    names = {
        "Make": "Image Make", "Model": "Image Model", "Software": "Image Software", "Artist": "Image Artist",
        "Copyright": "Image Copyright", "Lens": "EXIF LensModel", "Exposure": "EXIF ExposureTime",
        "ISO": "EXIF ISOSpeedRatings", "Focal length": "EXIF FocalLength",
    }  # fmt: skip
    photo.info = {n: v for n, t in names.items() if (v := clean(tags.get(t)))}
    photo.taken = camera_date(tags.get("EXIF DateTimeOriginal"))
    try:
        photo.latitude, photo.longitude = exifread.utils.get_gps_coords(tags) or (None, None)
        photo.width = int(str(tags.get("EXIF ExifImageWidth") or 0))
        photo.height = int(str(tags.get("EXIF ExifImageLength") or 0))
    except (ValueError, TypeError, AttributeError, ZeroDivisionError):
        pass
    return photo


def clean(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    if isinstance(value, tuple):
        value = value[0] if value else ""
    return re.sub(r"[\x00-\x1f]+", " ", str(value)).strip()


def prettify(info: dict[str, str]) -> None:
    """Exposure 0.004 -> 1/250 s, and so on."""
    try:
        if value := float(info.get("Exposure") or 0):
            info["Exposure"] = f"1/{round(1 / value)} s" if value < 0.5 else f"{value:g} s"
        if value := float(info.get("Aperture") or 0):
            info["Aperture"] = f"f/{value:.3g}"
        if value := float(info.get("Focal length") or 0):
            info["Focal length"] = f"{value:.3g} mm"
    except (ValueError, ZeroDivisionError):
        pass


def camera_date(value: object) -> str:
    try:
        return datetime.strptime(clean(value)[:19], "%Y:%m:%d %H:%M:%S").isoformat()
    except ValueError:
        return ""


def coordinates(gps: dict) -> tuple[float | None, float | None]:
    try:
        lat, lon = ((float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600) for v in (gps[2], gps[4]))
        lat = -lat if clean(gps.get(1)).upper().startswith("S") else lat
        lon = -lon if clean(gps.get(3)).upper().startswith("W") else lon
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError):
        return None, None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
        return None, None  # 0,0 is what a phone writes before it has a fix
    return round(lat, 6), round(lon, 6)


def keywords(image: Pillow.Image) -> str:
    """Keywords added in a photo program (IPTC or XMP)."""
    words: list[str] = []
    try:
        iptc = IptcImagePlugin.getiptcinfo(image) or {}
        found = iptc.get((2, 25), [])
        words += [clean(w) for w in (found if isinstance(found, list) else [found])]
    except Exception:
        pass
    xmp = image.info.get("xmp") or b""
    xmp = xmp.decode("utf-8", "replace") if isinstance(xmp, bytes) else str(xmp)
    if subject := re.search(r"<dc:subject>(.*?)</dc:subject>", xmp, re.S):
        words += [clean(w) for w in re.findall(r"<rdf:li[^>]*>(.*?)</rdf:li>", subject[1], re.S)]
    return ", ".join(dict.fromkeys(w for w in words if w))


def jpeg_is_cut_short(path: str) -> str:
    """A complete JPEG has an end marker. Some cameras add data after it, so look in the last 64 KB first."""
    with open(path, "rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        stream.seek(max(0, size - 65536))
        if b"\xff\xd9" in stream.read():
            return ""
        stream.seek(0)
        return "" if b"\xff\xd9" in stream.read() else "The photo is cut short"


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
