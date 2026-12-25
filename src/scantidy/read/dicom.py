"""Read one DICOM file: header, geometry, and a quick check of its pixels."""

from __future__ import annotations

import hashlib
import os
import re
import warnings

import pydicom

from scantidy.config import PER_SLICE, SCAN_KEYWORDS
from scantidy.geometry import direction, floats, projected
from scantidy.model import Image, Record
from scantidy.read.header import BIG_ENDIAN, DEFLATED, EXPLICIT, IMPLICIT, UNDEFINED, Header, read_header, text
from scantidy.read.masks import MASKS, describe
from scantidy.read.planes import in_groups

DICOMDIR = "1.2.840.10008.1.3.10"

ENHANCED = {f"1.2.840.10008.5.1.4.1.1.{n}" for n in ("2.1", "4.1", "4.4", "128.1", "130")}  # CT, MR, colour MR, PET

DOSE = "1.2.840.10008.5.1.4.1.1.481.2"

SHARED_KEYWORDS = tuple(k for k in SCAN_KEYWORDS if k not in PER_SLICE)


def read_dicom(path: str, declared: bool = True) -> Record:
    size = os.path.getsize(path)
    with open(path, "rb") as stream:
        header = read_header(stream, size)
        values = header.values
        if DICOMDIR in (header.media, values.get("SOPClassUID")):
            return None
        if not any(k in values for k in ("SOPInstanceUID", "Modality", "Rows")):
            return (path, "Damaged file: no readable DICOM header") if declared else None
        for name in ("Rows", "Columns", "NumberOfFrames", "BitsAllocated", "SamplesPerPixel"):
            if not re.fullmatch(r"\d+", values.get(name, "0")):
                del values[name]  # everything after this may rely on whole numbers
        fingerprint, damaged = check_pixels(stream, header, size)
    kind = values.get("SOPClassUID")
    offsets = read_frames(path, values) if kind in ENHANCED else read_dose(path) if kind == DOSE else []
    described = describe(path) if kind in MASKS and not damaged else {}
    numbers = floats(values.get("ImagePositionPatient", ""))
    number = values.get("InstanceNumber", "")
    return Image(
        path=path,
        size=size,
        uid=values.get("SOPInstanceUID", ""),
        number=int(number) if re.fullmatch(r"-?\d+", number) else None,
        position=(numbers[0], numbers[1], numbers[2]) if len(numbers) == 3 else None,
        tags={k: values[k] for k in SHARED_KEYWORDS if k in values} | described,
        print_=fingerprint,
        damaged=damaged,
        offsets=offsets,
    )


def read_frames(path: str, values: dict[str, str]) -> list[float]:
    """Slice positions of an enhanced multi-frame file, in mm along the scan axis, one per frame.

    The geometry and the settings of these files are stored per frame, not in the main header. What all frames share is
    added to `values`, so that the rest of the program finds it in the usual place.
    """

    groups = ["SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=groups)
        shared = (dataset.get(groups[0]) or [{}])[0]

        frames = list(dataset.get(groups[1]) or [])
        directions = {in_groups(f, shared, "PlaneOrientationSequence", "ImageOrientationPatient") for f in frames}
        for group, keyword in (
            ("PixelMeasuresSequence", "PixelSpacing"),
            ("PixelMeasuresSequence", "SliceThickness"),
            ("CTXRayDetailsSequence", "KVP"),
            ("CTReconstructionSequence", "ConvolutionKernel"),
        ):
            if frames and (value := in_groups(frames[0], shared, group, keyword)):
                values.setdefault(keyword, value)
        normal = direction(next(iter(directions))) if len(directions) == 1 else None
        if not normal:
            return []
        values.setdefault("ImageOrientationPatient", next(iter(directions)))
        places = [floats(in_groups(f, shared, "PlanePositionSequence", "ImagePositionPatient")) for f in frames]
    return [round(projected(p, normal), 2) for p in places] if all(len(p) == 3 for p in places) else []


def read_dose(path: str) -> list[float]:
    """Planes of a radiation dose, in mm from the first."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = pydicom.dcmread(path, stop_before_pixels=True, force=True, specific_tags=["GridFrameOffsetVector"])
    return [round(v, 2) for v in floats(text(dataset, "GridFrameOffsetVector"))]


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
