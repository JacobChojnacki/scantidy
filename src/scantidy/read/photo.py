"""Read one photo: camera, date, place and keywords."""

from __future__ import annotations

import os
import re
import warnings

from datetime import datetime

from PIL import ExifTags, IptcImagePlugin
from PIL import Image as Pillow
from PIL.ImageFile import ImageFile

from scantidy.model import Photo, Record
from scantidy.read.names import patient_from_path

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


def keywords(image: ImageFile) -> str:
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
