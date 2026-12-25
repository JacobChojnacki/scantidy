"""What can be wrong between series: other patients, sister series, volumes that do not fit."""

from __future__ import annotations

import re

from collections import Counter, defaultdict

import pydicom

from scantidy.geometry import usual_step
from scantidy.model import NOTE, Finding, Image, Series, plural


def check_ends(all_series: list[Series]) -> None:
    """Slices missing before the first or after the last one leave no gap. Numbers and sister series give them away."""
    studies: dict[tuple[str, str], list[Series]] = defaultdict(list)
    for s in all_series:
        studies[s.patient, s.get("StudyInstanceUID")].append(s)
    for sisters in studies.values():
        for s in sisters:
            step = usual_step(s.offsets)
            if not step or len(s.images) != len(s.offsets):
                continue  # irregular, several volumes, or one multi-frame file
            count = len(s.images)
            numbers = sorted(i.number for i in s.images if i.number is not None)
            told = s.get("ImagesInAcquisition")
            if told.isdigit() and count < int(told) <= 5000 and numbers and numbers[-1] <= int(told) and not s.gaps:
                s.findings.append(Finding("ends", f"Only {count:,} of {int(told):,} images of this acquisition are here."))
                continue
            in_a_row = len(numbers) == count and numbers[-1] - numbers[0] == count - 1
            elsewhere = (
                {i.number for o in sisters if o is not s for i in o.images if i.number is not None and i.number < numbers[0]}
                if numbers
                else ()
            )
            if in_a_row and 1 < numbers[0] <= 1 + count and not elsewhere:
                text = f"The numbering starts at {numbers[0]}: the first {plural(numbers[0] - 1, 'slice')} may be missing."
                s.findings.append(Finding("ends", text, NOTE))
                continue
            for other in sisters:
                if (
                    other is s
                    or other.get("ImageOrientationPatient") != s.get("ImageOrientationPatient")
                    or not same_step(step, usual_step(other.offsets))
                ):
                    continue
                grid = {round(v, 1) for v in other.offsets}
                before = sum(v < s.offsets[0] - 0.5 * step for v in other.offsets)
                after = sum(v > s.offsets[-1] + 0.5 * step for v in other.offsets)
                if before + after and before + after <= 0.5 * count and all(round(v, 1) in grid for v in s.offsets):
                    where = " and ".join(f"{n} at the {end}" for n, end in ((before, "start"), (after, "end")) if n)
                    text = f"{plural(before + after, 'slice')} fewer than series {other.get('SeriesNumber')} {other.name} on the same grid ({where})."
                    s.findings.append(Finding("ends", text, NOTE))
                    break


def same_step(one: float, other: float | None) -> bool:
    return other is not None and abs(one - other) <= 0.05 * one


def check_volumes(all_series: list[Series]) -> None:
    """NIfTI volumes of one patient: do they fit on each other, and is one missing that nearly everybody has?"""
    volumes = [s for s in all_series if s.is_volume]
    folders: dict[str, list[Series]] = defaultdict(list)
    for s in volumes:
        folders[s.first.path.replace("\\", "/").rsplit("/", 1)[0]].append(s)
        if s.get("NoOrientation"):
            s.findings.append(Finding("no-direction", "No orientation is stored: left and right cannot be told apart."))
    sizes = Counter(len(f) for f in folders.values())
    if len(folders) < 5 or sizes.most_common(1)[0][0] < 2:
        return  # not one folder per patient
    have: Counter[str] = Counter(name for f in folders.values() for name in {s.name.casefold() for s in f})
    usual = [name for name, count in have.items() if 0.8 * len(folders) <= count < len(folders)]
    for found in folders.values():
        grids = Counter(s.get("Grid") for s in found)
        common, count = grids.most_common(1)[0]
        for s in found:
            if len(grids) > 1 and count > 1 and s.get("Grid") != common:
                s.findings.append(Finding("other-grid", "Another size or position than the other volumes of this patient."))
        if lacking := [n for n in usual if n not in {s.name.casefold() for s in found}]:
            found[0].findings.append(Finding("file-missing", f"This patient has no {' and no '.join(sorted(lacking))}; most others do."))


def check_patients(all_series: list[Series]) -> None:
    people: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    ids: dict[tuple[str, str], set[str]] = defaultdict(set)
    owners: dict[str, set[str]] = defaultdict(set)
    for s in all_series:
        owners[s.uid].add(s.patient)
        if not s.patient:
            continue
        for image in (s.first, s.images[-1]):
            for label, key in {"birth dates": "PatientBirthDate", "sexes": "PatientSex", "names": "PatientName"}.items():
                if value := re.sub(r"[\W_]+", " ", image.get(key)).casefold().strip():
                    people[s.patient][label].add(value)
        if s.get("PatientBirthDate") and s.get("PatientName") and s.get("PatientIdentityRemoved").upper() != "YES":
            name = re.sub(r"[\W_]+", " ", s.get("PatientName")).casefold().strip()
            ids[name, s.get("PatientBirthDate")].add(s.patient)
    other_ids: dict[str, set[str]] = defaultdict(set)
    for same in ids.values():
        for patient in same if len(same) > 1 else ():
            other_ids[patient] |= same - {patient}
    for s in all_series:
        if differs := [label for label, values in people.get(s.patient, {}).items() if len(values) > 1]:
            s.findings.append(Finding("patient-mix", f"Patient ID {s.patient} is used with different {' and '.join(differs)}."))
        if len(owners[s.uid]) > 1:
            s.findings.append(Finding("shared-series", "The same series ID is used for different patients."))
        if others := other_ids.get(s.patient):
            s.findings.append(Finding("two-ids", f"The same person also appears as patient {', '.join(sorted(others))}."))


def check_same_images(all_series: list[Series]) -> None:
    """Same pixels under another series ID. Under another patient this leaks test data into training."""
    where: dict[str, set[int]] = defaultdict(set)
    prints = [{i.print_: i for i in s.images if i.print_} for s in all_series]
    for index, images in enumerate(prints):
        for value in images:
            where[value].add(index)
    equal: dict[int, list[int]] = defaultdict(list)
    for index, images in enumerate(prints):
        shared = Counter(other for value in images if len(where[value]) <= 50 for other in where[value] if other > index)
        for other, count in shared.items():
            if count < 0.9 * min(len(images), len(prints[other])):
                continue
            common = [v for v in images if v in prints[other]]
            sample = {common[0], common[len(common) // 2], common[-1]}
            if not all(same_pixels(images[v], prints[other][v]) for v in sample):
                continue
            equal[index].append(other)
            equal[other].append(index)
    for index, others in equal.items():
        one = all_series[index]
        people = sorted({all_series[o].patient or "without ID" for o in others if all_series[o].patient != one.patient})
        if people:
            named = ", ".join(people[:3]) + (f" and {len(people) - 3} more" if len(people) > 3 else "")
            text = f"The same images are also stored for patient {named}. Training and test data could mix."
            one.findings.append(Finding("same-other-patient", text))
        if same := [all_series[o] for o in others if all_series[o].patient == one.patient]:
            label = f"series {same[0].get('SeriesNumber')} {same[0].name}".replace("  ", " ")
            more = f" and {plural(len(same) - 1, 'other')}" if len(same) > 1 else ""
            one.findings.append(Finding("same-images", f"The same images are also in {label}{more}.", NOTE))


def same_pixels(a: Image, b: Image) -> bool:
    """Compare the complete pixels of two files, whatever their headers say."""

    try:
        one, two = (pydicom.dcmread(i.path, specific_tags=["PixelData"], force=True).get("PixelData") for i in (a, b))
        return one is not None and one == two
    except Exception:
        return False
