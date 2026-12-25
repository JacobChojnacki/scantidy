"""Find what would cost hours later: missing slices, duplicates, mixed patients, unsafe files.

Every rule produces one plain sentence that says what is wrong. Rules never change a file.
"""

from __future__ import annotations

import re

from collections import Counter, defaultdict
from datetime import datetime

from clapeg.geometry import missing_slices, usual_step
from clapeg.model import NOTE, PROBLEM, Finding, Image, Library, Photo, Series, plural

VOLUMES = {"CT", "MR", "PT"}
# Modalities where the patient's name is commonly drawn into the picture itself.
OFTEN_BURNED_IN = {
    "US": "Ultrasound", "SC": "A secondary capture", "OT": "This image type", "ES": "Endoscopy",
    "XC": "A camera photo", "IVUS": "Ultrasound", "ECG": "An ECG", "GM": "Microscopy", "DOC": "A document",
}  # fmt: skip
REGIONS = {
    "head": "HEAD BRAIN SKULL NEURO CRANIUM".split(),
    "chest": "CHEST THORAX LUNG LUNGS".split(),
    "abdomen": "ABDOMEN LIVER KIDNEY PANCREAS".split(),
    "pelvis": "PELVIS PROSTATE".split(),
    "breast": "BREAST MAMMO MAMMOGRAPHY".split(),
    "spine": "SPINE CSPINE TSPINE LSPINE LUMBAR".split(),
    "leg": "KNEE ANKLE FOOT FEMUR LEG".split(),
    "arm": "HAND WRIST ELBOW SHOULDER ARM".split(),
}


# For lists, where there is room for a few words only. Others use their first sentence.
BRIEF = {
    "same-other-patient": "Same images, other patient", "same-images": "Same images, other series",
    "body-part": "Body part contradicts name", "burned-in": "May show patient details", "two-ids": "Same person, two IDs",
    "patient-mix": "Patient ID used twice", "shared-series": "Series ID used twice", "clash": "Image ID used twice",
    "mixed-size": "Mixed image sizes", "mixed-spacing": "Mixed pixel sizes", "mixed-direction": "Mixed directions",
    "no-geometry": "No position stored", "uneven": "Uneven slice distance", "incomplete": "Incomplete volume",
    "ends": "Ends may be missing", "other-grid": "Does not fit its neighbours", "no-direction": "Left and right unknown",
    "file-missing": "Volume missing", "wrong-date": "Date looks wrong", "no-date": "No camera date", "copy": "Exact copy", "no-hu": "No Hounsfield scale",
}  # fmt: skip


def brief(finding: Finding) -> str:
    return BRIEF.get(finding.code) or finding.text.split(". ")[0].split(" in ")[0].rstrip(".")


def check_library(library: Library) -> None:
    for series in library.series:
        series.findings = check_series(series)
    check_patients(library.series)
    check_ends(library.series)
    check_volumes(library.series)
    check_same_images(library.series)
    for series in library.series:
        series.findings.sort(key=lambda f: f.level != PROBLEM)
    check_photos(library.photos)


def check_series(series: Series) -> list[Finding]:
    found: list[Finding] = []
    images = series.images
    add = lambda code, text, level=PROBLEM: found.append(Finding(code, text, level))  # noqa: E731

    if damaged := [i for i in images if i.damaged]:
        add("damaged", f"{plural(len(damaged), 'file')} damaged. {damaged[0].damaged}.")
    if count := missing_slices(series):
        add("gap", f"{plural(count, 'slice')} missing in {plural(len(series.gaps), 'place')}.")
    elif len(series.offsets) >= 4 and series.modality in VOLUMES and usual_step(series.offsets) is None:
        add("uneven", "The distance between slices is not even.", NOTE)
    if series.offsets and not series.gaps and len(images) % len(series.offsets) and len(images) > len(series.offsets):
        add("incomplete", "Some positions have fewer images than others: one volume is incomplete.")

    uids = Counter(i.uid for i in images if i.uid)
    if clash := sum(n - 1 for n in uids.values() if n > 1):
        add("clash", f"{plural(clash, 'image shares', 'images share')} an ID with a different image.")
    if series.copies:
        add("copies", f"{plural(len(series.copies), 'file repeats', 'files repeat')} an image of this series.", NOTE)

    scout = bool(re.search(r"LOCALI[SZ]ER|SCOUT|SURVEY|PILOT", f"{series.get('ImageType')} {series.name}".upper()))
    if not scout:
        if len({(i.get("Rows"), i.get("Columns")) for i in images}) > 1:
            add("mixed-size", "Images of different sizes are mixed in this series.")
        if len({i.get("PixelSpacing") for i in images}) > 1:
            add("mixed-spacing", "Images with different pixel sizes in mm are mixed in this series.")
        if len({rounded(i.get("ImageOrientationPatient")) for i in images}) > 1:
            add("mixed-direction", "Slices in different directions are mixed in this series.", NOTE)

    if not series.patient:
        if series.modality == "NIfTI":
            add("no-patient", "The file name does not say which patient this is.", NOTE)
        else:
            add("no-patient", "No patient ID.")
    if series.modality in VOLUMES and not scout and images[0].get("Rows") and not multiframe(images[0]):
        missing = [n for k, n in {"PixelSpacing": "pixel size", "ImageOrientationPatient": "direction"}.items() if not series.get(k)]
        if any(i.position is None for i in images):
            missing.append("slice position")
        if missing:
            add("no-geometry", f"Not stored: {', '.join(missing)}. Distances cannot be measured.")
    if series.modality == "CT" and images[0].get("Rows") and not series.get("RescaleSlope") and not multiframe(images[0]):
        add("no-hu", "No scale to Hounsfield units.")
    if text := body_part_conflict(series):
        add("body-part", text)
    if reason := burned_in(images):
        add("burned-in", reason, NOTE)
    return found


def multiframe(image: Image) -> bool:
    return (image.get("NumberOfFrames") or "1") not in ("0", "1")


def rounded(value: str) -> tuple[float, ...]:
    try:
        return tuple(round(float(v), 2) + 0.0 for v in value.split("\\")) if value else ()
    except ValueError:
        return ()


def regions_in(text: str) -> set[str]:
    words = set(re.split(r"[^A-Z]+", text.upper()))
    return {name for name, terms in REGIONS.items() if words & set(terms)}


def body_part_conflict(series: Series) -> str:
    """The body part field comes from the scan protocol and is often wrong; the description knows better."""
    tag = regions_in(series.get("BodyPartExamined"))
    described = regions_in(f"{series.get('SeriesDescription')} {series.get('StudyDescription')}")
    if not tag or not described or tag & described:
        return ""
    return f"The body part field says {series.body_part.lower()}, but the description says {' and '.join(sorted(described))}."


def burned_in(images: list[Image]) -> str:
    """Reason to believe that patient details are visible in the picture; "" when there is none."""
    for image in images:
        if not image.get("Rows"):
            continue
        flag = image.get("BurnedInAnnotation").upper()
        if flag == "YES":
            return "The file says patient details are drawn into the image."
        if flag == "NO":
            continue
        if kind := OFTEN_BURNED_IN.get(image.get("Modality").upper()):
            return f"{kind} often has patient details drawn into the image."
        kinds = image.get("ImageType").upper().split("\\")
        if "SCREEN SAVE" in kinds or ("SECONDARY" in kinds and image.get("SOPClassUID").startswith("1.2.840.10008.5.1.4.1.1.7")):
            return "Screenshots often have patient details drawn into the image."
    return ""


# ---------------------------------------------------------------- between series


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
    volumes = [s for s in all_series if s.modality == "NIfTI"]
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
    from clapeg.scan import same_pixels

    where: dict[str, set[int]] = defaultdict(set)
    prints = [{i.print_: i for i in s.images if i.print_} for s in all_series]
    for index, images in enumerate(prints):
        for value in images:
            where[value].add(index)
    for index, images in enumerate(prints):
        shared = Counter(other for value in images if len(where[value]) <= 50 for other in where[value] if other > index)
        for other, count in shared.items():
            if count < 0.9 * min(len(images), len(prints[other])):
                continue
            common = [v for v in images if v in prints[other]]
            sample = {common[0], common[len(common) // 2], common[-1]}
            if not all(same_pixels(images[v], prints[other][v]) for v in sample):
                continue
            a, b = all_series[index], all_series[other]
            for one, two in ((a, b), (b, a)):
                if one.patient != two.patient:
                    text = f"The same images are also stored for patient {two.patient or 'without ID'}. Training and test data could mix."
                    one.findings.append(Finding("same-other-patient", text))
                else:
                    label = f"series {two.get('SeriesNumber')} {two.name}".replace("  ", " ")
                    one.findings.append(Finding("same-images", f"The same images are also in {label}.", NOTE))


# ---------------------------------------------------------------- photos


def check_photos(photos: list[Photo]) -> None:
    same = defaultdict(list)
    for photo in photos:
        photo.findings = check_photo(photo)
        if photo.digest:
            same[photo.digest].append(photo)
    for group in same.values():
        # The oldest file with the shortest path counts as the original.
        for photo in sorted(group, key=lambda p: (len(p.path), p.path))[1:]:
            photo.findings.append(Finding("copy", "An exact copy of another photo.", NOTE))


def check_photo(photo: Photo) -> list[Finding]:
    found = []
    if photo.damaged:
        found.append(Finding("damaged", f"{photo.damaged}."))
    if photo.taken:
        when = datetime.fromisoformat(photo.taken)
        reset = when.month == when.day == 1 and when.hour == 0 and when.minute < 10
        if when > datetime.now() or when.year < 1990:
            found.append(Finding("wrong-date", f"The camera date {photo.taken[:10]} cannot be right."))
        elif reset:
            found.append(Finding("wrong-date", "The camera clock was probably not set.", NOTE))
    elif photo.camera:
        found.append(Finding("no-date", "The camera did not store a date.", NOTE))
    if photo.latitude is not None:
        found.append(Finding("location", "Shows where it was taken.", NOTE))
    return found
