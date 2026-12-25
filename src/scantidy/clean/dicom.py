"""Clean one DICOM file: header, writing, face. Then search the result for leaks."""

from __future__ import annotations

import io
import re
import warnings

import numpy as np
import pydicom

from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import PYDICOM_IMPLEMENTATION_UID

from scantidy.clean.codes import Coder
from scantidy.clean.header import PIXEL_TAGS, Cleaned, Options, clean_dataset, method_code
from scantidy.clean.heads import face_in_slice
from scantidy.clean.words import SAFE_WORDS
from scantidy.clean.writing import find_text, lines_of, overlap
from scantidy.read.header import open_dicom


class LeakError(Exception):
    pass


def edit_pixels(dataset: Dataset, cover_text: bool, alignment) -> tuple[int, bool]:
    """Black out writing and the face region. Returns (places with text, whether a face region was removed)."""

    if not cover_text and alignment is None:
        return 0, False
    frames = int(dataset.get("NumberOfFrames") or 1)
    pixels = np.array(dataset.pixel_array)
    colour = int(dataset.get("SamplesPerPixel") or 1) > 1
    stack = pixels if frames > 1 else pixels[None]
    kind = str(dataset.PhotometricInterpretation)
    black: float = stack.max() if kind == "MONOCHROME1" else 0 if colour else stack.min()
    lookup = None
    if kind == "PALETTE COLOR":
        lookup = pydicom.pixels.apply_color_lut(np.arange(int(stack.max()) + 1, dtype=stack.dtype)[None], dataset)[0]
        black = int(lookup.astype(float).sum(axis=-1).argmin())

    places = 0
    if cover_text:
        chosen = sorted({round(i * (frames - 1) / 7) for i in range(8)})  # writing stays in place during a film

        def seen(index: int) -> np.ndarray:
            image = stack[index]
            if lookup is not None:
                image = lookup[image]
                return (image / max(1, lookup.max()) * 255).astype(np.uint8)
            return image

        covered: list[tuple[int, int, int, int]] = []
        for turn in range(3):
            # First everything that may be writing. After that only sure lines: the edges of black boxes
            # look like letters to the model, and anatomy must not be eaten up piece by piece.
            find = find_text if turn == 0 else lines_of
            boxes = {b for index in chosen for b in find(seen(index)) if all(overlap(b, c) < 0.2 for c in covered)}
            if not boxes:
                break
            if turn == 2:
                raise LeakError("There may still be writing in the image")
            covered += boxes
            for left, top, right, bottom in boxes:
                stack[:, top:bottom, left:right] = black
        places = len(covered)
        if sum((r - x) * (b - y) for x, y, r, b in covered) > 0.35 * stack.shape[1] * stack.shape[2]:
            raise LeakError("Too much writing in the image")
        dataset.BurnedInAnnotation = "NO"

    face_removed = False
    if alignment is not None and not alignment.brain_only:
        right_down = [float(v) for v in dataset.ImageOrientationPatient]
        down_step, right_step = (float(v) for v in dataset.PixelSpacing)
        right, down = np.array(right_down[:3]) * right_step, np.array(right_down[3:]) * down_step
        face = face_in_slice(alignment, [float(v) for v in dataset.ImagePositionPatient], right, down, stack.shape[1:3])
        stack[:, face] = black
        face_removed = bool(face.any())
    if places or face_removed:
        kind = "RGB" if colour else kind
        dataset.set_pixel_data(stack if frames > 1 else stack[0], kind, int(dataset.BitsStored), generate_instance_uid=False)
    return places, face_removed


def clean_dicom(
    source: str, coder: Coder, options: Options, cover_text: bool = False, alignment=None, ids: tuple[str, ...] = ()
) -> tuple[bytes, Cleaned]:
    """Return the cleaned file as bytes. Raises LeakError if a patient detail is still in it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = open_dicom(source)
        places, _ = edit_pixels(dataset, cover_text, alignment)
        syntax = dataset.file_meta.TransferSyntaxUID  # after editing: changed pixels are stored uncompressed
        cleaned = clean_dataset(dataset, coder, options, ids)
        cleaned.places = places
        if cover_text:
            dataset.DeidentificationMethodCodeSequence.append(method_code("113101", "Clean Pixel Data Option"))
        if alignment is not None:
            dataset.RecognizableVisualFeatures = "NO"
            dataset.DeidentificationMethodCodeSequence.append(method_code("113102", "Clean Recognizable Visual Features Option"))
        meta = FileMetaDataset()  # the old one can name the hospital's systems
        meta.TransferSyntaxUID = pydicom.uid.UID(syntax)
        meta.MediaStorageSOPClassUID = pydicom.uid.UID(str(dataset.get("SOPClassUID") or "1.2.840.10008.5.1.4.1.1.7"))
        meta.MediaStorageSOPInstanceUID = pydicom.uid.UID(str(dataset.get("SOPInstanceUID") or coder.uid(source)))
        meta.ImplementationClassUID = PYDICOM_IMPLEMENTATION_UID
        dataset.file_meta, dataset.preamble = meta, b"\0" * 128
        buffer = io.BytesIO()
        dataset.save_as(buffer, enforce_file_format=True)
    data = buffer.getvalue()
    if leak := find_leak(data, dataset, cleaned.known):
        raise LeakError(leak)
    return data, cleaned


def find_leak(data: bytes, dataset: Dataset, known: list[str]) -> str:
    """Search the written header for the patient's details, byte by byte."""
    pixels = sum(len(dataset[t].value or b"") for t in PIXEL_TAGS if t in dataset and isinstance(dataset[t].value, bytes))
    header = data[: len(data) - pixels] if pixels else data
    for item in dataset.get("DeidentificationMethodCodeSequence") or []:
        header = header.replace(str(item.CodeMeaning).encode(), b"")  # our own note, not the patient's
    for word in known:
        if len(word) < 5 or word.casefold() in SAFE_WORDS:
            continue  # short words occur by chance; they were already checked field by field
        for encoding in ("utf-8", "latin-1", "iso8859-2"):
            try:
                needle = re.escape(word.encode(encoding))
            except UnicodeEncodeError:
                continue
            if re.search(rb"(?<![\w.])" + needle + rb"(?![\w.])", header, re.I):
                return "A patient detail was still present after cleaning"
    return ""
