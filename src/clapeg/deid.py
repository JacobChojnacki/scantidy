"""Remove patient details, following the DICOM standard (PS3.15 Annex E, Basic Profile).

Which field gets which treatment comes from the table published with the standard, as packaged by
`dicom-anonymizer`. On top of the table, clapeg removes every private field, every name field and
every unknown ID, looks for the patient's own name and ID in all text that is left, and finally
searches the written file for them again.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import os
import re
import secrets
import struct
import warnings

from base64 import b32encode
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import cache

import numpy as np
import pydicom

from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.multival import MultiValue
from pydicom.sequence import Sequence
from pydicom.uid import PYDICOM_IMPLEMENTATION_UID

from clapeg import __version__
from clapeg.scan import cache_folder

TABLE = "dicomfields_2026c"
PATIENT_NAME, PATIENT_ID, BIRTH_DATE = 0x00100010, 0x00100020, 0x00100030
DESCRIPTIONS = {0x00081030, 0x0008103E, 0x00181030}  # study, series, protocol
CHARACTERISTICS = {0x00100040, 0x00101010, 0x00101020, 0x00101030}  # sex, age, size, weight
FREE_TEXT = {"LO", "SH", "ST", "LT", "UT", "UC"}
PIXEL_TAGS = {0x7FE00008, 0x7FE00009, 0x7FE00010}

# Only these words survive in a description. The standard recommends keeping what is known to be
# safe over deleting what is known to be unsafe: nobody can list every surname.
SAFE_WORDS = frozenset(
    """
    t1 t1w t2 t2w t2star pd pdw flair stir spair dixon dwi dti adc swi swan gre tse fse se ir epi asl dsc dce perf perfusion
    diffusion trace fa rcbv rcbf cbv cbf mtt tmax tof mra mrv mrcp mrs cine truefisp fiesta vibe lava thrive mprage mpr mip
    minip spgr bravo space cube vista fast turbo spin echo gradient recovery inversion weighted map 2d 3d 4d fs fatsat fat
    sat water opp phase in out ax axial tra transverse sag sagittal cor coronal obl oblique pre post contrast gad gd c plus
    minus with without w wo t1ce t1gd t1c t1n t2f
     native plain enhanced dynamic delayed delay early late arterial venous portal nephrographic
    ct mr mri pet pt spect cbct cta dx cr mg xa rf nm us angio angiography topogram scout localizer localiser survey head brain
    skull neck chest thorax lung lungs mediastinum heart cardiac coronary aorta abdomen liver kidney kidneys pancreas spleen
    pelvis prostate bladder uterus breast spine cervical thoracic lumbar sacrum cspine tspine lspine knee ankle foot hip
    femur leg hand wrist elbow shoulder arm extremity whole body orbit orbits sinus sinuses temporal iac tmj bone soft tissue
    window kernel sharp smooth standard std recon reconstruction reformat thin thick slice slices iso isotropic mm sms ap pa
    lat lateral left right l r supine prone inspiration expiration breath hold breathhold free breathing ac nac attn corrected
    uncorrected fdg psma tracer dose low high res resolution routine protocol screening followup baseline and of the
    tumor tumour glioma stroke trauma metastasis metastases lesion seg segmentation mask
    """.split()
)
SAFE_PATTERN = re.compile(
    r"b\d{1,4}|\d{1,2}|\d(\.\d{1,2})|\d{1,2}(\.\d{1,2})?mm|t[12]w?|te\d{1,3}|\d{1,3}x\d{1,3}|\d{2,3}kv|i\d{2}f?|b\d{2}[fs]|dir\d{1,3}|\d{1,3}dir"
)
TITLES = {"dr", "mr", "mrs", "ms", "miss", "prof", "professor", "sir", "pan", "pani", "sig", "for", "by", "patient", "pat", "name"}


@dataclass
class Options:
    research: bool = False  # keep sex, age, size, weight, safe words of descriptions, and shifted dates
    project: str = "default"  # another project gives the same patient another code
    hide_faces: bool = True  # in head scans and photos


@dataclass
class Cleaned:
    dataset: Dataset
    code: str
    patient_id: str
    known: list[str] = field(default_factory=list)
    places: int = 0  # places with writing that were blacked out


# ---------------------------------------------------------------- codes that stay the same


class Coder:
    """Turns IDs into codes that are always the same on this computer and mean nothing elsewhere."""

    def __init__(self, secret: bytes) -> None:
        self.secret = secret

    @classmethod
    def for_project(cls, project: str) -> Coder:
        name = re.sub(r"[^\w-]+", "_", project)
        path = cache_folder() / f"{name}.key"
        try:
            with open(path, "xb") as stream:
                os.chmod(path, 0o600)
                stream.write(secrets.token_bytes(32))
        except FileExistsError:
            pass
        secret = path.read_bytes()
        if len(secret) != 32:
            raise ValueError(f"The key file is damaged: {path}")
        return cls(secret)

    def digest(self, kind: str, value: str) -> bytes:
        return hmac.new(self.secret, f"{kind}:{value}".encode(), hashlib.sha256).digest()

    def patient(self, patient_id: str) -> str:
        return "P-" + b32encode(self.digest("patient", patient_id.strip().casefold()))[:8].decode()

    def uid(self, uid: str) -> str:
        return f"2.25.{int.from_bytes(self.digest('uid', uid)[:16], 'big')}"

    def shift(self, patient_id: str) -> timedelta:
        """Days to move this patient's dates back: 1 to 10 years, the same for every date."""
        return timedelta(days=365 + int.from_bytes(self.digest("shift", patient_id.strip().casefold())[:4], "big") % 3285)


@cache
def actions() -> tuple[dict[int, str], list[tuple[int, int, str]]]:
    """The standard's table: tag -> action, and (mask, value, action) for repeating groups."""
    from dicomanonymizer.dicomfields_selector import dicom_anonymization_database_selector

    exact, masked = {}, []
    for category, action in {
        "U_TAGS": "uid", "Z_TAGS": "empty", "X_Z_TAGS": "empty", "D_TAGS": "dummy", "Z_D_TAGS": "dummy", "X_D_TAGS": "dummy",
        "X_Z_D_TAGS": "dummy", "X_Z_U_STAR_TAGS": "inside", "X_TAGS": "delete",
    }.items():  # fmt: skip
        for tag in dicom_anonymization_database_selector(TABLE)[category]:
            if len(tag) == 2:
                exact[tag[0] << 16 | tag[1]] = action
            else:
                group, element, group_mask, element_mask = tag
                masked.append((group_mask << 16 | element_mask, group << 16 | element, action))
    return exact, masked


def action_for(tag: int) -> str:
    exact, masked = actions()
    if tag in exact:
        return exact[tag]
    return next((action for mask, value, action in masked if tag & mask == value), "")


# ---------------------------------------------------------------- one DICOM file


def clean_dataset(dataset: Dataset, coder: Coder, options: Options) -> Cleaned:
    """Remove patient details from a dataset in place."""
    patient_id = str(dataset.get("PatientID") or "").strip()
    person = patient_id or str(dataset.get("StudyInstanceUID") or dataset.get("SOPInstanceUID") or "unknown")
    code = coder.patient(person)
    known = identifiers(dataset)
    unusual = [k for k in known if k.casefold() not in SAFE_WORDS]  # a Mr Hand must not cost the body part HAND
    shift = coder.shift(person)

    def visit(level: Dataset) -> None:
        for tag in list(level.keys()):
            number = int(tag)
            group = number >> 16
            if group % 2 or group in (0, 2) or 0x6000 <= group <= 0x60FF or 0x5000 <= group <= 0x50FF or number == 0xFFFCFFFC:
                del level[tag]  # private fields, overlays, curves, trailing padding
                continue
            if number in PIXEL_TAGS or tag.element == 0:
                continue
            try:
                element = level[tag]
                treat(level, element, number)
            except Exception:
                # A field that cannot be understood cannot be judged either.
                level.pop(tag, None)

    def treat(level: Dataset, element, number: int) -> None:
        action, vr = action_for(number), element.VR
        if options.research:
            if number in CHARACTERISTICS:
                element.value = safe_characteristic(number, str(element.value or "").strip())
                return
            if number in DESCRIPTIONS:
                element.value = safe_description(str(element.value or ""))
                return
            if number != BIRTH_DATE and vr in ("DA", "DT"):
                element.value = moved_date(element.value, shift)
                return
            if vr == "TM":
                return
        if vr == "SQ":
            if action in ("delete", "empty", "dummy"):
                if action == "delete":
                    del level[element.tag]
                else:
                    element.value = Sequence()
                return
            for item in element.value or []:
                visit(item)
            return
        if action == "delete":
            del level[element.tag]
        elif action == "empty":
            element.value = None
        elif action == "dummy":
            dummy(level, element)
        elif vr == "UI":
            values = element.value if element.VM > 1 else [element.value]
            mapped = [v if not v or str(v).startswith("1.2.840.10008.") else coder.uid(str(v)) for v in values]
            element.value = mapped if element.VM > 1 else mapped[0]
        elif vr in ("PN", "DA", "DT", "TM"):
            element.value = None  # not in the table, but a name or a date all the same
        elif vr == "CS":
            values = element.value if element.VM > 1 else [element.value]
            if any(contains_known(str(v or ""), unusual) for v in values):
                element.value = [v for v in values if not contains_known(str(v or ""), unusual)] or None
        elif vr in FREE_TEXT and contains_known(str(element.value or ""), known):
            element.value = "REMOVED"
        elif vr in ("UN", "OB") and group_is_unknown(element):
            del level[element.tag]

    keep_diffusion(dataset)
    visit(dataset)
    dataset.PatientName = code
    dataset.PatientID = code
    dataset.PatientIdentityRemoved = "YES"
    dataset.LongitudinalTemporalInformationModified = "MODIFIED" if options.research else "REMOVED"
    dataset.DeidentificationMethod = f"clapeg {__version__}, PS3.15 2026c"
    codes = {"113100": "Basic Application Confidentiality Profile"}
    if options.research:
        codes |= {
            "113105": "Clean Descriptors Option",
            "113107": "Retain Longitudinal Temporal Information Modified Dates Option",
            "113108": "Retain Patient Characteristics Option",
        }
    dataset.DeidentificationMethodCodeSequence = Sequence([method_code(*c) for c in codes.items()])
    return Cleaned(dataset, code, patient_id, known)


# Where scanners hide the diffusion weighting: (creator, group, element) of b-value and gradient direction.
DIFFUSION = [
    (("SIEMENS MR HEADER", 0x0019, 0x0C), ("SIEMENS MR HEADER", 0x0019, 0x0E)),
    (("Image Private Header", 0x0065, 0x09), ("Image Private Header", 0x0065, 0x37)),  # United Imaging
    (("Philips Imaging DD 001", 0x2001, 0x03), None),
    (("GEMS_PARM_01", 0x0043, 0x39), None),  # GE stores the direction in its own coordinates
]


def keep_diffusion(dataset: Dataset) -> None:
    """Copy b-value and gradient direction to the standard fields, before private fields are removed.

    Only plain numbers in the expected range are copied, so nothing about the patient can slip through.
    """

    def numbers(place) -> list[float]:
        try:
            creator, group, element = place
            value = dataset.private_block(group, creator)[element].value
            if isinstance(value, bytes):
                value = [v[0] for v in struct.iter_unpack("<d", value)] if len(value) in (8, 24) else value.decode("ascii").split("\\")
            return [float(v) for v in (value if isinstance(value, (list, MultiValue)) else [value])]
        except (KeyError, TypeError, ValueError, struct.error):
            return []

    for weighting, direction in DIFFUSION:
        if "DiffusionBValue" not in dataset and (found := numbers(weighting)):
            value = found[0] - 1e9 if found[0] >= 1e9 else found[0]  # GE adds 10^9 to some
            if 0 <= value <= 20000 and (value or weighting[0] != "GEMS_PARM_01"):
                dataset.DiffusionBValue = value
        if direction and "DiffusionGradientOrientation" not in dataset:
            found = numbers(direction)
            if len(found) == 3 and all(-1.001 <= v <= 1.001 for v in found):
                dataset.DiffusionGradientOrientation = found


def group_is_unknown(element) -> bool:
    return element.keyword == ""


def method_code(value: str, meaning: str) -> Dataset:
    item = Dataset()
    item.CodeValue, item.CodingSchemeDesignator, item.CodeMeaning = value, "DCM", meaning
    return item


def dummy(level: Dataset, element) -> None:
    if element.value in (None, ""):
        return
    vr = element.VR
    if vr == "UI":
        del level[element.tag]
    elif vr in ("DA", "DT", "TM"):
        element.value = {"DA": "19000101", "DT": "19000101000000", "TM": "000000"}[vr]
    elif vr in FREE_TEXT | {"PN", "CS", "AE"}:
        element.value = "REMOVED"
    elif vr == "AS":
        element.value = "000Y"
    elif vr in ("DS", "IS"):
        element.value = "0"
    else:
        del level[element.tag]


def moved_date(value: object, shift: timedelta) -> object:
    values = value if isinstance(value, (list, MultiValue)) else [value]
    moved = []
    for text in (str(v or "") for v in values):
        try:
            moved.append((datetime.strptime(text[:8], "%Y%m%d") - shift).strftime("%Y%m%d") + text[8:])
        except ValueError:
            moved.append("")  # not a date: it could be anything, so it goes
    return moved if len(moved) > 1 else moved[0]


def safe_characteristic(number: int, value: str) -> str:
    """Only values of the expected form are kept: people type anything into any field."""
    if number == 0x00100040:
        return value if value in ("M", "F", "O") else ""
    if number == 0x00101010:
        return capped_age(value)
    return value if re.fullmatch(r"\d{1,3}(\.\d+)?", value) else ""


def capped_age(value: str) -> str:
    """Above 89 a person becomes recognisable by age alone (HIPAA safe harbor)."""
    found = re.fullmatch(r"(\d{3})([DWMY])", value.strip())
    if not found:
        return ""
    return "090Y" if found[2] == "Y" and int(found[1]) > 89 else found[0]


def safe_description(value: str) -> str:
    """'AX T1 POST Kowalski 1980' -> 'AX T1 POST'."""
    kept, skip = [], False
    for word in re.split(r"[^\w.]+|_", value):
        plain = word.casefold().strip(".")
        if plain in TITLES:
            skip = True  # 'Dr. Hand' is a person, 'hand' is not
            continue
        if not skip and (plain in SAFE_WORDS or SAFE_PATTERN.fullmatch(plain)):
            kept.append(word.strip("."))
        skip = False
    # Lone numbers can be pieces of a date ('12.03.80'); at most one may stay.
    if sum(k.replace(".", "").isdigit() for k in kept) > 1:
        kept = [k for k in kept if not k.replace(".", "").isdigit()]
    return " ".join(kept)[:64]


def identifiers(dataset: Dataset) -> list[str]:
    """Words that identify this patient: parts of every name, IDs, accession number, birth date."""
    found: set[str] = set()

    def visit(level: Dataset) -> None:
        for tag in level.keys():
            try:
                element = level[tag]
            except Exception:
                continue
            if element.VR == "SQ":
                for item in element.value or []:
                    visit(item)
            elif element.VR == "PN":
                parts = [w for w in re.split(r"[\W\d_]+", str(element.value or "")) if w]
                found.update(w for w in parts if len(w) >= 3)
                if len(parts) > 1:  # "Li" alone is too short to search for, "Li Wu" is not
                    found.update({" ".join(parts), " ".join(reversed(parts))})
            elif element.keyword in ("PatientID", "AccessionNumber", "PatientBirthDate", "OtherPatientIDs", "StudyID", "AdmissionID"):
                found.update(v.strip() for v in str(element.value or "").split("\\") if len(v.strip()) >= 4)

    visit(dataset)
    return sorted(found)


def contains_known(value: str, known: list[str]) -> bool:
    return any(re.search(rf"(?<![^\W_]){loose(k)}(?![^\W_])", value, re.I) for k in known)


def loose(word: str) -> str:
    """Pattern for a word or name, whatever stands between its parts: 'Li Wu', 'Li^Wu', 'LI, WU'."""
    return r"[\W_]+".join(re.escape(part) for part in word.split())


def edit_pixels(dataset: Dataset, cover_text: bool, alignment) -> tuple[int, bool]:
    """Black out writing and the face region. Returns (places with text, whether a face region was removed)."""
    from clapeg.visible import face_in_slice, find_text, lines_of, overlap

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


def clean_dicom(source: str, coder: Coder, options: Options, cover_text: bool = False, alignment=None) -> tuple[bytes, Cleaned]:
    """Return the cleaned file as bytes. Raises LeakError if a patient detail is still in it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = pydicom.dcmread(source, force=True)
        places, _ = edit_pixels(dataset, cover_text, alignment)
        old = dataset.file_meta if hasattr(dataset, "file_meta") else FileMetaDataset()
        syntax = old.get("TransferSyntaxUID")
        if not syntax:
            explicit, little = dataset.original_encoding
            syntax = "1.2.840.10008.1.2" if not explicit else "1.2.840.10008.1.2.1" if little else "1.2.840.10008.1.2.2"
        cleaned = clean_dataset(dataset, coder, options)
        cleaned.places = places
        if cover_text:
            dataset.DeidentificationMethodCodeSequence.append(method_code("113101", "Clean Pixel Data Option"))
        if alignment is not None:
            dataset.RecognizableVisualFeatures = "NO"
            dataset.DeidentificationMethodCodeSequence.append(method_code("113102", "Clean Recognizable Visual Features Option"))
        meta = FileMetaDataset()  # the old one can name the hospital's systems
        meta.TransferSyntaxUID = pydicom.uid.UID(syntax)
        meta.MediaStorageSOPClassUID = dataset.get("SOPClassUID") or "1.2.840.10008.5.1.4.1.1.7"
        meta.MediaStorageSOPInstanceUID = dataset.get("SOPInstanceUID") or coder.uid(source)
        meta.ImplementationClassUID = PYDICOM_IMPLEMENTATION_UID
        dataset.file_meta, dataset.preamble = meta, b"\0" * 128
        buffer = io.BytesIO()
        dataset.save_as(buffer, enforce_file_format=True)
    data = buffer.getvalue()
    if leak := find_leak(data, dataset, cleaned.known):
        raise LeakError(leak)
    return data, cleaned


class LeakError(Exception):
    pass


def find_leak(data: bytes, dataset: Dataset, known: list[str]) -> str:
    """Search the written header for the patient's details, byte by byte."""
    pixels = sum(len(dataset[t].value or b"") for t in PIXEL_TAGS if t in dataset and isinstance(dataset[t].value, bytes))
    header = data[: len(data) - pixels] if pixels else data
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


# ---------------------------------------------------------------- photos


def clean_photo(source: str, hide_faces: bool = False) -> tuple[bytes, str, int]:
    """Photo without camera data, location or comments, its extension, and how many faces were covered.

    The picture itself is only touched, and only then saved anew, if a face was found in it.
    """
    if hide_faces:
        from PIL import Image as Pillow
        from PIL import ImageOps

        from clapeg.visible import cover_faces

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
    from PIL import Image as Pillow
    from PIL import ImageOps

    with Pillow.open(source) as image:  # HEIC, TIFF, WebP: rewritten without loss as PNG
        if getattr(image, "n_frames", 1) > 1:
            raise LeakError("This photo has several pages and cannot be cleaned")
        upright = ImageOps.exif_transpose(image)
        plain = Pillow.new(upright.mode, upright.size)
        plain.paste(upright)
        if upright.mode == "P":
            plain.putpalette(upright.getpalette())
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
    from PIL import Image as Pillow

    exif = Pillow.Exif()
    try:
        exif.load(b"Exif\0\0" + tiff)
        value = int(exif.get(0x0112) or 1)
    except Exception:
        return 1
    return value if 1 <= value <= 8 else 1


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


PNG_KEEP = {b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"iCCP", b"pHYs", b"sBIT", b"bKGD", b"cICP"}
