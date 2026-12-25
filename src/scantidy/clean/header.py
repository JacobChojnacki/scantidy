"""Remove patient details, following the DICOM standard (PS3.15 Annex E, Basic Profile).

Which field gets which treatment comes from the table published with the standard, as packaged by
`dicom-anonymizer`. On top of the table, scantidy removes every private field, every name field and
every unknown ID, looks for the patient's own name and ID in all text that is left, and finally
searches the written file for them again.
"""

from __future__ import annotations

import re
import struct

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import cache

from pydicom.dataset import Dataset
from pydicom.multival import MultiValue
from pydicom.sequence import Sequence

from scantidy import __version__
from scantidy.clean.codes import Coder
from scantidy.clean.words import SAFE_WORDS, contains_known, identifiers, safe_description

TABLE = "dicomfields_2026c"

PATIENT_NAME, PATIENT_ID, BIRTH_DATE = 0x00100010, 0x00100020, 0x00100030

DESCRIPTIONS = {0x00081030, 0x0008103E, 0x00181030}  # study, series, protocol

# Organs and tumours in segmentations. Without a name the segmentation is useless, so its safe words always stay.
STRUCTURES = {0x30060026, 0x00620005, 0x00620006, 0x00620020, 0x00700080, 0x00700081}

CHARACTERISTICS = {0x00100040, 0x00101010, 0x00101020, 0x00101030}  # sex, age, size, weight

FREE_TEXT = {"LO", "SH", "ST", "LT", "UT", "UC"}

PIXEL_TAGS = {0x7FE00008, 0x7FE00009, 0x7FE00010}


@dataclass
class Options:
    research: bool = False  # keep sex, age, size, weight, safe words of descriptions, and shifted dates
    project: str = "default"  # another project gives the same patient another code
    hide_faces: bool = True  # in head scans and photos
    facts: tuple[str, ...] = ()  # columns of tables in the folder that go with the copy, under the codes


@dataclass
class Cleaned:
    dataset: Dataset
    code: str
    patient_id: str
    known: list[str] = field(default_factory=list)
    places: int = 0  # places with writing that were blacked out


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


def clean_dataset(dataset: Dataset, coder: Coder, options: Options, ids: tuple[str, ...] = ()) -> Cleaned:
    """Remove patient details from a dataset in place.

    `ids`: everything this person is called, if there are several IDs. All files of one person then get one code.
    """
    patient_id = str(dataset.get("PatientID") or "").strip()
    person = ids[0] if ids else patient_id or str(dataset.get("StudyInstanceUID") or dataset.get("SOPInstanceUID") or "unknown")
    code = coder.patient(person)
    known = list(dict.fromkeys([*identifiers(dataset), *(i for i in ids if len(i) >= 4)]))
    keep_diffusion(dataset)
    Cleaner(coder, options, known, coder.shift(person)).visit(dataset)
    dataset.PatientName = code
    dataset.PatientID = code
    dataset.PatientIdentityRemoved = "YES"
    dataset.LongitudinalTemporalInformationModified = "MODIFIED" if options.research else "REMOVED"
    dataset.DeidentificationMethod = f"scantidy {__version__}, PS3.15 2026c"
    codes = {"113100": "Basic Application Confidentiality Profile"}
    if options.research:
        codes |= {
            "113105": "Clean Descriptors Option",
            "113107": "Retain Longitudinal Temporal Information Modified Dates Option",
            "113108": "Retain Patient Characteristics Option",
        }
    dataset.DeidentificationMethodCodeSequence = Sequence([method_code(*c) for c in codes.items()])
    return Cleaned(dataset, code, patient_id, known)


class Cleaner:
    """Goes through all fields of one file, also those inside other fields."""

    def __init__(self, coder: Coder, options: Options, known: list[str], shift: timedelta) -> None:
        self.coder, self.options, self.known, self.shift = coder, options, known, shift
        self.unusual = [k for k in known if k.casefold() not in SAFE_WORDS]  # a Mr Hand must not cost the body part HAND

    def visit(self, level: Dataset) -> None:
        for tag in list(level.keys()):
            number = int(tag)
            if is_unwanted(number):
                del level[tag]
            elif number not in PIXEL_TAGS and tag.element != 0:
                try:
                    self.treat(level, level[tag], number)
                except Exception:
                    # A field that cannot be understood cannot be judged either.
                    level.pop(tag, None)

    def treat(self, level: Dataset, element, number: int) -> None:
        if number in STRUCTURES:
            element.value = safe_description(str(element.value or "")) or "Structure"
        elif not (self.options.research and self.keep_for_research(element, number)):
            action = action_for(number)
            if element.VR == "SQ":
                self.treat_sequence(level, element, action)
            elif action == "delete":
                del level[element.tag]
            elif action == "empty":
                element.value = None
            elif action == "dummy":
                dummy(level, element)
            else:
                self.treat_unlisted(level, element)

    def keep_for_research(self, element, number: int) -> bool:
        """Sex, age, size, weight, safe words of descriptions, moved dates. True when the field is done."""
        if number in CHARACTERISTICS:
            element.value = safe_characteristic(number, str(element.value or "").strip())
        elif number in DESCRIPTIONS:
            element.value = safe_description(str(element.value or ""))
        elif number != BIRTH_DATE and element.VR in ("DA", "DT"):
            element.value = moved_date(element.value, self.shift)
        else:
            return element.VR == "TM"
        return True

    def treat_sequence(self, level: Dataset, element, action: str) -> None:
        if action == "delete":
            del level[element.tag]
        elif action in ("empty", "dummy"):
            element.value = Sequence()
        else:
            for item in element.value or []:
                self.visit(item)

    def treat_unlisted(self, level: Dataset, element) -> None:
        """Fields the standard's table does not mention, and IDs."""
        vr = element.VR
        values = list(element.value) if element.VM > 1 else [element.value]
        if vr == "UI":
            mapped = [v if not v or str(v).startswith("1.2.840.10008.") else self.coder.uid(str(v)) for v in values]
            element.value = mapped if element.VM > 1 else mapped[0]
        elif vr in ("PN", "DA", "DT", "TM"):
            element.value = None  # not in the table, but a name or a date all the same
        elif vr == "CS":
            if any(contains_known(str(v or ""), self.unusual) for v in values):
                element.value = [v for v in values if not contains_known(str(v or ""), self.unusual)] or None
        elif vr in ("IS", "DS"):
            if any(str(v) in self.known for v in values):  # a patient ID can be written into a number field
                element.value = None
        elif vr in FREE_TEXT and contains_known(str(element.value or ""), self.known):
            element.value = "REMOVED"
        elif vr in ("UN", "OB") and group_is_unknown(element):
            del level[element.tag]


def is_unwanted(number: int) -> bool:
    """Private fields, overlays, curves, trailing padding."""
    group = number >> 16
    return bool(group % 2) or group in (0, 2) or 0x6000 <= group <= 0x60FF or 0x5000 <= group <= 0x50FF or number == 0xFFFCFFFC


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
