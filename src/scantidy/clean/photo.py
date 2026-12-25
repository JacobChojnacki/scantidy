"""Clean one photo: camera data, place, comments and, if wanted, faces."""

from __future__ import annotations

import io
import struct

import numpy as np

from PIL import Image as Pillow

from scantidy.clean.dicom import LeakError


def clean_photo(source: str, hide_faces: bool = False) -> tuple[bytes, str, int]:
    """Photo without camera data, location or comments, its extension, and how many faces were covered.

    The picture itself is only touched, and only then saved anew, if a face was found in it.
    """
    if hide_faces:
        from PIL import Image as Pillow
        from PIL import ImageOps

        from scantidy.clean.faces import cover_faces

        with Pillow.open(source) as image:
            jpeg, profile = image.format == "JPEG", image.info.get("icc_profile")
            covered, faces = cover_faces(np.asarray(ImageOps.exif_transpose(image).convert("RGB")))
        if faces:
            buffer = io.BytesIO()
            Pillow.fromarray(covered).save(buffer, "JPEG" if jpeg else "PNG", icc_profile=profile, **({"quality": 95} if jpeg else {}))
            return buffer.getvalue(), ".jpg" if jpeg else ".png", faces
    return *strip_photo(source), 0


def strip_photo(source: str) -> tuple[bytes, str]:
    with open(source, "rb") as stream:
        data = stream.read()
    if data.startswith(b"\xff\xd8"):
        return clean_jpeg(data), ".jpg"
    if data.startswith(b"\x89PNG"):
        return clean_png(data), ".png"
    if data.startswith(b"BM"):
        return data, ".bmp"  # this format has no room for details
    from PIL import ImageOps

    with Pillow.open(source) as image:  # HEIC, TIFF, WebP: rewritten without loss as PNG
        if getattr(image, "n_frames", 1) > 1:
            raise LeakError("This photo has several pages and cannot be cleaned")
        upright = ImageOps.exif_transpose(image)
        plain = Pillow.new(upright.mode, upright.size)
        plain.paste(upright)
        if upright.mode == "P":
            plain.putpalette(upright.getpalette() or [])
        buffer = io.BytesIO()
        plain.save(buffer, "PNG", icc_profile=image.info.get("icc_profile"))
        return buffer.getvalue(), ".png"


def clean_jpeg(data: bytes) -> bytes:
    """Copy the picture, leave out every information block, and stop at the end of the first picture."""
    out, turn, at = bytearray(b"\xff\xd8"), 1, 2
    while at < len(data) - 1:
        if data[at] != 0xFF:
            raise LeakError("This photo is damaged and cannot be cleaned")
        marker = data[at + 1]
        if marker == 0xFF:
            at += 1
            continue
        if marker == 0xD9:
            out += b"\xff\xd9"
            break
        length = struct.unpack(">H", data[at + 2 : at + 4])[0]
        block = data[at : at + 2 + length]
        at += 2 + length
        if marker == 0xE1 and block[4:10] == b"Exif\0\0":
            turn = jpeg_turn(block[10:]) or turn
        keep = not (0xE0 <= marker <= 0xEF or marker == 0xFE) or marker == 0xE0 and block[4:8] == b"JFIF"
        keep = keep or marker == 0xE2 and block[4:15] == b"ICC_PROFILE" or marker == 0xEE and block[4:9] == b"Adobe"
        if keep:
            out += block
        if marker == 0xDA:  # compressed picture: runs until a marker that is not a restart marker
            end = at
            while True:
                end = data.find(b"\xff", end)
                if end < 0 or end + 1 >= len(data):
                    raise LeakError("This photo is cut short and cannot be cleaned")
                if data[end + 1] == 0 or 0xD0 <= data[end + 1] <= 0xD7:
                    end += 2
                elif data[end + 1] == 0xFF:
                    end += 1
                else:
                    break
            out += data[at:end]
            at = end
    if turn != 1:  # keep only which way is up
        tiff = b"MM\x00*\x00\x00\x00\x08\x00\x01\x01\x12\x00\x03\x00\x00\x00\x01" + bytes([0, turn, 0, 0]) + b"\0\0\0\0"
        body = b"Exif\0\0" + tiff
        out[2:2] = b"\xff\xe1" + struct.pack(">H", len(body) + 2) + body
    return bytes(out)


def jpeg_turn(tiff: bytes) -> int:

    exif = Pillow.Exif()
    try:
        exif.load(b"Exif\0\0" + tiff)
        value = int(exif.get(0x0112) or 1)
    except Exception:
        return 1
    return value if 1 <= value <= 8 else 1


PNG_KEEP = {b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"iCCP", b"pHYs", b"sBIT", b"bKGD", b"cICP"}


def clean_png(data: bytes) -> bytes:
    out, at = bytearray(data[:8]), 8
    while at + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[at : at + 8])
        if kind not in (b"tEXt", b"zTXt", b"iTXt", b"eXIf", b"tIME") and (kind[0] < 97 or kind in PNG_KEEP):
            out += data[at : at + 12 + length]
        at += 12 + length
        if kind == b"IEND":
            break
    return bytes(out)
