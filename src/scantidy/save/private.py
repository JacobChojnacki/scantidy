"""The copy without patient details."""

from __future__ import annotations

import csv
import hashlib
import os
import re

from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np

from scantidy.check.rules import OFTEN_BURNED_IN, burned_in, regions_in
from scantidy.clean.codes import Coder
from scantidy.clean.dicom import LeakError, clean_dicom
from scantidy.clean.header import Options
from scantidy.clean.heads import align_head
from scantidy.clean.photo import clean_photo
from scantidy.clean.slides import cannot_clean, clean_slide
from scantidy.clean.volumes import clean_volume
from scantidy.clean.words import safe_description
from scantidy.clean.writing import written_on_all
from scantidy.geometry import floats, normal_of, projected
from scantidy.model import VOLUME_FILES, Image, Library, Photo, Series, plural
from scantidy.read.cache import cache_folder
from scantidy.read.labels import structures_of
from scantidy.read.pixels import frames_of, load_slice
from scantidy.read.volumes import is_volume, load_volume, scan_geometry
from scantidy.save.files import Result, check_target, exact_copies, finish, never, new_folder, nothing, safe_name
from scantidy.save.tables import cell, facts_to_share, save_fact_table, write_csv
from scantidy.save.workers import in_workers
from scantidy.scan import Progress

DOCUMENTS = ("1.2.840.10008.5.1.4.1.1.88.", "1.2.840.10008.5.1.4.1.1.104.")  # reports, PDF


def hold_back(series: Series) -> str:
    """Reason why a series cannot be cleaned at all."""
    if series.get("SOPClassUID").startswith(DOCUMENTS) or series.modality in ("SR", "DOC"):
        return "Reports and documents contain free text that cannot be cleaned safely."
    if series.modality == "Slide":
        return cannot_clean(series.first.path)
    return ""


def shows_the_skin(series: Series) -> bool:
    """Contours of the skin on a head scan: drawn in 3D, they show the face as well as the scan does."""
    if series.modality != "RTSTRUCT":
        return False
    return any(re.search(r"(?i)body|skin|external|patient|outline|surface|face|head", s.name) for s in structures_of(series.first))


def hides_text(series: Series) -> bool:
    """Types of image that usually carry writing are cleaned one by one, even if the file claims there is none."""
    return bool(burned_in(series.images)) or series.modality in OFTEN_BURNED_IN


def is_head(series: Series) -> bool | None:
    """True or False if the file says so; None if it does not."""
    if series.modality not in ("MR", "CT", "PT", *VOLUME_FILES):
        return False
    said = regions_in(f"{series.get('BodyPartExamined')} {series.get('StudyDescription')} {series.name}")
    return "head" in said if said else None


def _look(job: tuple[str, list]):
    """Runs in a worker process, before cleaning: ("face", ...) aligns a head, ("text", ...) looks for writing."""

    kind, given = job
    try:
        if kind == "text":
            return written_on_all([load_slice(*place).values for place in given])
        if len(given) == 1:
            voxels, header = load_volume(given[0])
            return align_head(voxels.transpose(2, 1, 0), *scan_geometry(header))
        paths, spacing, orientation, positions = given
        volume = np.stack([load_slice(path).values for path in paths])
        right, down = np.array(orientation[:3]), np.array(orientation[3:])
        step = np.array(positions[-1]) - np.array(positions[0])
        distance = float(np.linalg.norm(step)) / max(1, len(paths) - 1)
        directions = np.stack([right, down, step / max(1e-6, float(np.linalg.norm(step)))], axis=1)
        return align_head(volume, positions[0], (spacing[1], spacing[0], distance), directions.ravel())
    except Exception:
        return None  # counts as "could not be checked"


def one_volume(series: Series) -> list[Image]:
    """One image per position, in order along the scan axis; of several time points, the first."""
    normal = normal_of(series.first)
    volume: dict[float, Image] = {}
    for image in series.images:
        if not image.damaged:
            volume.setdefault(round(projected(image.position, normal), 2), image)
    return [volume[key] for key in sorted(volume)]


def prepare_images(series: list[Series], hide_faces: bool, stop: Callable[[], bool], progress: Progress) -> tuple[dict, dict, list, list]:
    """(series -> alignment of the head, series -> reason to hold it back, series without a recognisable head, bare brains).

    Keys are series IDs with patient.
    """
    unclear: list[Series] = []
    bare: list[Series] = []  # look like a brain without skull and face, but nothing in the file says that it is a head
    alignments: dict[tuple[str, str], object] = {}
    reasons: dict[tuple[str, str], str] = {}
    jobs: list[tuple[str, list]] = []
    meant: list[list[Series]] = []
    frames: dict[tuple, list[Series]] = defaultdict(list)
    for s in series:
        if hides_text(s) or not s.get("Rows") or s.modality == "Slide" or s.is_mask:
            continue  # cleaned image by image
        shown = frames_of([i for i in s.images if not i.damaged])
        if not s.is_volume and shown and "MOSAIC" not in s.get("ImageType").upper():  # rows of small brains look like lines of text
            jobs.append(("text", [shown[len(shown) * q // 4] for q in ((1, 2, 3) if len(shown) > 3 else (0,))]))
            meant.append([s])
        head = is_head(s)
        if not hide_faces or head is False:
            continue
        if s.is_volume:
            if not s.is_mask:
                jobs.append(("face", [s.first.path]))
                meant.append([s])
        elif len(s.offsets) >= 10 and len(s.images) >= len(s.offsets):
            # Series of one examination share their coordinates: one alignment serves them all.
            frames[s.patient, s.get("FrameOfReferenceUID") or s.uid].append(s)
        elif head and s.frames >= 10:
            reasons[s.uid, s.patient] = "The face cannot be removed: slice positions are not stored in the usual way."
        elif head and (normal := normal_of(s.first)) and abs(normal[0]) > 0.8:
            reasons[s.uid, s.patient] = "Single slices from the side show the profile of the face."
    for together in frames.values():
        best = max(together, key=lambda s: (is_head(s) is True, len(s.offsets)))
        images = one_volume(best)
        geometry = [floats(best.get("PixelSpacing")), floats(best.get("ImageOrientationPatient")), [i.position for i in images]]
        jobs.append(("face", [[i.path for i in images], *geometry]))
        meant.append(together)

    for done, (job, group, found) in enumerate(zip(jobs, meant, in_workers(_look, jobs, stop, fewest=4)), 1):
        for s in group:
            key = (s.uid, s.patient)
            if job[0] == "text":
                if found:
                    reasons[key] = "There is writing in the image. Look at it first."
            elif found is not None and found.reliable and not (found.brain_only and not is_head(s)):
                alignments[key] = found
            elif is_head(s):
                reasons[key] = "The face could not be removed reliably."
            elif found is not None and found.reliable:
                bare.append(s)
            else:
                unclear.append(s)
        progress(done, len(jobs))
    return alignments, reasons, unclear, bare


_coder: Coder
_options: Options


def _start_worker(secret: bytes, options: Options) -> None:
    global _coder, _options

    _coder, _options = Coder(secret), options


def _clean_one(job: tuple) -> tuple[str, str, str, int, str]:
    """Runs in a worker process: (source, target, digest, places covered, problem)."""

    source, target, kind, cover_text, alignment, ids = job
    covered = 0
    try:
        if kind == "slide":
            path = Path(target)
            path.parent.mkdir(parents=True, exist_ok=True)
            covered = int(clean_slide(source, path))
            with path.open("rb") as stream:
                return source, target, hashlib.file_digest(stream, "sha256").hexdigest(), covered, ""
        if kind == "photo":
            data, suffix, covered = clean_photo(source, _options.hide_faces)
            target += suffix
        elif is_volume(source):
            data = clean_volume(source, alignment)
        else:
            data, cleaned = clean_dicom(source, _coder, _options, cover_text, alignment, ids)
            covered = cleaned.places
        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(data).hexdigest()
        try:
            with open(path, "xb") as stream:
                stream.write(data)
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("The copy differs after writing. Check the drive.")
        except (OSError, ValueError):
            path.unlink(missing_ok=True)
            raise
        return source, target, digest, covered, ""
    except LeakError as error:
        return source, target, "", 0, f"HELD {error}"
    except Exception as error:
        return source, target, "", 0, str(error)[:200] or type(error).__name__


def save_without_details(
    library: Library, series: list[Series], photos: list[Photo], parent: str | os.PathLike, options=None,
    progress: Progress = nothing, stop: Callable[[], bool] = never,
) -> Result:  # fmt: skip

    options = options or Options()
    check_target(library, parent, sum(s.size for s in series) + sum(p.size for p in photos))
    coder = Coder.for_project(options.project)
    result = Result(new_folder(parent, f"scantidy copy without patient details {date.today()}"))
    work = result.folder.with_name(result.folder.name + " (incomplete)")
    work.mkdir()

    jobs: list[tuple] = []
    wanted = facts_to_share(library, options.facts)
    patients: dict[str, tuple[str, str]] = {}
    codes: dict[str, str] = {}
    studies: dict[str, list[str]] = defaultdict(list)  # code -> its studies, in order
    numbers: Counter[str] = Counter()  # code -> series so far
    alignments, reasons, unclear, brains = prepare_images(series, options.hide_faces, stop, progress)
    without_face = 0
    names: dict[int, str] = {}
    called = library.ids_of_people()
    uses: Counter[tuple[str, str]] = Counter()
    for s in sorted(series, key=lambda s: s.is_mask):  # scans first
        reason = hold_back(s) or reasons.get((s.uid, s.patient), "")
        shown = alignments.get((s.scan.uid, s.scan.patient)) if s.scan else None
        has_face = s.scan is not None and (is_head(s.scan) or (shown is not None and not shown.brain_only))
        if not reason and options.hide_faces and has_face and shows_the_skin(s):
            reason = "It contains the outline of the skin, which shows the face."
        if reason:
            result.held_back += [(i.path, reason) for i in s.images]
            continue
        ids = called.get(s.patient.casefold(), ())
        code = coder.patient(library.person(s) or s.get("StudyInstanceUID") or s.first.uid or s.first.path)
        remember_person(patients, code, s)
        codes[code] = library.person(s)
        if (study := s.get("StudyInstanceUID")) not in studies[code]:
            studies[code].append(study)
        numbers[code] += 1
        alignment, cover_text = alignments.get((s.uid, s.patient)), hides_text(s)
        without_face += alignment is not None and not alignment.brain_only
        if s.is_volume:
            name = f"{numbers[code]:03d}_{safe_description(s.name).replace(' ', '_') or 'volume'}"
            if s.is_mask and s.scan is not None and id(s.scan) in names:
                name = f"{names[id(s.scan)]}_mask"  # so that the two are found together again
                uses[code, name] += 1
                name += f"_{uses[code, name]}" if uses[code, name] > 1 else ""
            names[id(s)] = name
            jobs.append((s.first.path, str(work / f"Scans/NIfTI/{code}/{name}.nii.gz"), "nifti", False, alignment, ()))
            continue
        if s.modality == "Slide":
            suffix = os.path.splitext(s.first.path)[1].lower()
            jobs.append((s.first.path, str(work / f"Slides/{code}/slide {numbers[code]:03d}{suffix}"), "slide", False, None, ()))
            continue
        place = f"study {studies[code].index(study) + 1}/series {numbers[code]:03d}"
        folder = f"Scans/{safe_name(s.modality, 'Unknown type')}/{code}/{place}"
        for index, image in enumerate(s.images, 1):
            if image.damaged:
                result.held_back.append((image.path, f"{image.damaged}."))
            else:
                jobs.append((image.path, str(work / folder / f"{index:04d}.dcm"), "dicom", cover_text, alignment, ids))
    unique = [p for p in photos if not any(f.code == "copy" for f in p.findings)]
    for index, p in enumerate(unique, 1):
        if p.format in ("RAW", "GIF") or p.damaged:
            result.held_back.append((p.path, f"{p.damaged}." if p.damaged else f"{p.format} photos cannot be cleaned safely."))
        else:
            jobs.append((p.path, str(work / "Photos" / f"photo {index:05d}"), "photo", False, None, ()))

    rows = []
    source_kind = {job[0]: job[2] for job in jobs}
    cleaned = in_workers(_clean_one, jobs, stop, _start_worker, (coder.secret, options))
    text_in = faces_in = labels_in = 0
    for done, (source, target, digest, covered, problem) in enumerate(cleaned, 1):
        if problem.startswith("HELD "):
            result.held_back.append((source, problem[5:] + "."))
        elif problem:
            result.failed.append((source, problem))
        else:
            rows.append((Path(target).relative_to(work).as_posix(), digest))
            result.saved += 1
            what = source_kind[source]
            labels_in += what == "slide" and covered > 0
            faces_in += what == "photo" and covered > 0
            text_in += what == "dicom" and covered > 0
        progress(done, len(jobs))
    result.stopped = stop() and result.saved + len(result.failed) < len(jobs)
    bare = sum(a.brain_only for a in alignments.values()) + len(brains)
    for count, text in (
        (bare, f"{plural(bare, 'head scan')} had no skull and no face any more, so there was nothing to remove."),
        (len(unclear), f"No head was recognised in {plural(len(unclear), 'volume')}, so nothing was removed there. Look at them."),
        (text_in, f"Writing was blacked out in {plural(text_in, 'image')}."),
        (without_face, f"The face was removed from {plural(without_face, 'head scan')}. The brain was not touched."),
        (labels_in, f"The photo of the label was removed from {plural(labels_in, 'slide')}."),
        (faces_in, f"Faces were covered in {plural(faces_in, 'photo')}."),
    ):
        if count:
            result.changed.append(text)
    # No original names or paths in here: this file travels with the copy.
    write_csv(work / "files.csv", ["file", "sha256"], sorted(rows))
    result.left_out, different = exact_copies(series, photos)
    result.held_back += [(path, "Differs from another file with the same ID.") for _, path in different]
    if wanted:
        save_fact_table(wanted, codes, work / "patients.csv")
    if patients:
        result.link_table = save_link_table(options.project, patients)
    finish(work, result)
    return result


def remember_person(patients: dict[str, tuple[str, str]], code: str, s: Series) -> None:
    """The original IDs and names behind a code. Someone with two IDs has both in the list."""
    before = patients.get(code, ("", ""))
    said = (s.patient, s.get("PatientName"))
    patients[code] = tuple("; ".join(dict.fromkeys(filter(None, [*old.split("; "), new]))) for old, new in zip(before, said))  # type: ignore[assignment]


def save_link_table(project: str, patients: dict[str, tuple[str, str]]) -> Path:
    """Which code belongs to which patient. Kept on this computer only, never next to the copy."""
    name = re.sub(r"[^\w-]+", "_", project)
    path = cache_folder() / f"{name} patients.csv"
    known: dict[str, tuple[object, ...]] = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8-sig") as stream:
            known = {row["code"]: (row["patient ID"], row["name"]) for row in csv.DictReader(stream)}
    known |= {code: tuple(cell(v) for v in person) for code, person in patients.items()}
    write_csv(path, ["code", "patient ID", "name"], sorted((c, *p) for c, p in known.items()))
    path.chmod(0o600)
    return path
