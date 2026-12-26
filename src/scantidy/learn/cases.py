"""Turn series and photos into cases, and tie together what belongs to one person."""

from __future__ import annotations

import os
import re

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from scantidy.model import Library, Photo, Series, nice_date

PARTS = ("train", "validation", "test")


def fold(number: int) -> str:
    return f"fold {number}"


def in_turn(part: str) -> tuple[int, int]:
    """Training, validation and test in this order; folds by their number."""
    return (0, PARTS.index(part)) if part in PARTS else (1, int(part.split()[-1]))


def parts_of(cases: list[Case]) -> list[str]:
    return sorted({c.part for c in cases}, key=in_turn)


PART_WORDS = {
    "train": "train", "training": "train", "val": "validation", "valid": "validation", "validation": "validation",
    "dev": "validation", "test": "test", "testing": "test", "holdout": "test",
}  # fmt: skip
KIND_FOLDERS = set(
    "mr mri ct pet pt us ultrasound xray x-ray cr dx mg slide slides wsi pathology histology histopathology radiology imaging "
    "scans images photos masks labels segmentations dicom nifti t1 t1w t1c t1ce t1gd t2 t2w flair dwi adc anat func seg".split()
)


@dataclass(slots=True)
class Case:
    """One series or one photo."""

    item: Series | Photo
    patient: str
    folders: tuple[str, ...]
    facts: dict[str, str]
    links: list[tuple] = field(default_factory=list)  # equal links tie cases together
    label: str = ""
    about: tuple[str, ...] = ()  # of the patient: what the split goes by, and what is spread evenly
    spread: tuple[str, ...] = ()  # the same in a few groups: an age becomes “over 52 to 61”
    given: str = ""  # the part it already is in, by folder name
    group: int = -1
    part: str = ""

    @property
    def key(self) -> str:
        """Place inside the dataset. The same on every computer, so the same seed gives the same split everywhere."""
        return "/".join((*self.folders, os.path.basename(self.paths[0])))

    @property
    def kind(self) -> str:
        """CT, MR, Slide, Photo. Segmentations are no kind of their own: they belong to their scan."""
        if isinstance(self.item, Photo):
            return "Photo"
        return "Segmentation" if self.item.is_mask else self.item.kind

    @property
    def paths(self) -> list[str]:
        return self.item.paths if isinstance(self.item, Series) else [self.item.path]


def make_cases(library: Library, series: list[Series], photos: list[Photo], patients: dict[str, str]) -> list[Case]:
    cases = []
    for s in series:
        if not s.get("Rows") and not s.is_mask:
            continue  # reports, plans and other files without an image
        if s.is_volume:
            facts = {
                "volume": s.name, "image size": f"{s.get('Columns')} x {s.get('Rows')} x {s.get('NumberOfFrames')}",
                "voxel size": " x ".join([*s.get("PixelSpacing").split("\\"), s.get("SliceThickness")]),
            }  # fmt: skip
        else:
            facts = {
            "sex": s.get("PatientSex"), "age": age_band(s), "type": s.modality, "manufacturer": s.get("Manufacturer"),
            "scanner": s.get("ManufacturerModelName"), "field strength": s.get("MagneticFieldStrength"),
            "slice thickness": s.get("SliceThickness"), "image size": f"{s.get('Columns')} x {s.get('Rows')}",
            }  # fmt: skip
        links: list[tuple] = [("series", s.uid)] if s.get("SeriesInstanceUID") else []
        if s.scan is not None:
            links.append(("series", s.scan.uid))  # a segmentation goes where its scan goes
        if s.get("StudyInstanceUID"):
            links.append(("study", s.get("StudyInstanceUID")))
        patient = patients.get(s.first.path) or library.person(s)
        links += [("patient", p.casefold()) for p in dict.fromkeys((patient, s.patient)) if p]
        name = re.sub(r"[\W_]+", " ", s.get("PatientName")).casefold().strip()
        if name and s.get("PatientBirthDate") and s.get("PatientIdentityRemoved").upper() != "YES":
            links.append(("person", name, s.get("PatientBirthDate")))
        cases.append(Case(s, patient, folders_of(library.root, s.first.path), facts, links))
    for p in photos:
        facts = {"image size": f"{p.width} x {p.height}", "format": p.format, "camera": p.camera}
        patient = patients.get(p.path) or library.person(p)
        links = [("patient", i.casefold()) for i in dict.fromkeys((patient, p.patient)) if i]
        cases.append(Case(p, patient, folders_of(library.root, p.path), facts, links))
    find_labels(cases)
    return cases


def folders_of(root: str, path: str) -> tuple[str, ...]:
    return Path(path).relative_to(root).parts[:-1]


def age_band(s: Series) -> str:
    years = re.fullmatch(r"(\d{3})Y", s.get("PatientAge"))
    age = int(years[1]) if years else None
    born, seen = nice_date(s.get("PatientBirthDate")), nice_date(s.get("StudyDate"))
    if age is None and born and seen:
        age = (date.fromisoformat(seen) - date.fromisoformat(born)).days // 365
    if age is None or not 0 <= age < 120:
        return ""
    return "under 18" if age < 18 else "18 to 39" if age < 40 else "40 to 64" if age < 65 else "65 and over"


def find_labels(cases: list[Case]) -> None:
    """Many datasets keep the label in the folder name: tumour/, healthy/. Folders like train/ are not labels."""
    rest = []
    for case in cases:
        words = [PART_WORDS.get(f.casefold()) for f in case.folders]
        case.given = next((w for w in words if w), "")
        rest.append([f for f, w in zip(case.folders, words) if not w])
    for depth in range(4):
        counts = Counter(f[depth].casefold() if len(f) > depth else "" for f in rest)
        if len(counts) == 1 and "" not in counts:
            continue
        if 2 <= len(counts) <= 20 and "" not in counts and min(counts.values()) >= 5:
            if name_kinds(cases, [f[depth].casefold() for f in rest]):
                return
            for case, folders in zip(cases, rest):
                case.label = folders[depth].casefold()
        return


def name_kinds(cases: list[Case], folders: list[str]) -> bool:
    """Do the folders say how an image was made (mri/, slides/) and not what the patient has?"""
    if set(folders) <= KIND_FOLDERS:
        return True
    kinds, people = defaultdict(set), defaultdict(set)
    for case, folder in zip(cases, folders):
        kinds[folder].add(case.kind)
        if case.patient:
            people[case.patient.casefold()].add(folder)
    one_each = all(len(k - {"Segmentation"}) <= 1 for k in kinds.values()) and len({frozenset(k) for k in kinds.values()}) > 1
    return one_each and any(len(f) > 1 for f in people.values())


def tie(cases: list[Case], pairs: list[tuple[int, int]]) -> int:
    """Give every case the number of its group. Returns how many groups there are."""
    parent = list(range(len(cases)))

    def top(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first: dict[tuple, int] = {}
    for i, case in enumerate(cases):
        for link in case.links:
            parent[top(i)] = top(first.setdefault(link, i))
    for a, b in pairs:
        parent[top(b)] = top(a)
    numbers: dict[int, int] = {}
    for i, case in enumerate(cases):
        case.group = numbers.setdefault(top(i), len(numbers))
    return len(numbers)


def in_groups(cases: list[Case]) -> list[list[Case]]:
    groups: dict[int, list[Case]] = defaultdict(list)
    for case in cases:
        groups[case.group].append(case)
    return list(groups.values())


def kinds_of(cases: list[Case]) -> str:
    """What there is of one person: "MR, Slide"."""
    return ", ".join(sorted({c.kind for c in cases} - {"Segmentation"})) or "Segmentation"
