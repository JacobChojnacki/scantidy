"""Save a clean copy. The source is only read; a copy counts as saved after it was read back and compared."""

from __future__ import annotations

import csv
import hashlib
import multiprocessing
import os
import re
import shutil
import unicodedata

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from clapeg import __version__
from clapeg.checks import OFTEN_BURNED_IN, burned_in, regions_in
from clapeg.config import KEYS
from clapeg.geometry import missing_slices, normal_of, projected
from clapeg.model import Image, Library, Photo, Series, plural
from clapeg.nifti import clean_nifti, is_nifti, load_volume, scan_geometry
from clapeg.pixels import frames_of
from clapeg.reader import floats, now_utc
from clapeg.scan import cache_folder, file_digest

Progress = Callable[[int, int], None]
DOCUMENTS = ("1.2.840.10008.5.1.4.1.1.88.", "1.2.840.10008.5.1.4.1.1.104.")  # reports, PDF
BLOCK = 1 << 20


@dataclass
class Result:
    folder: Path
    saved: int = 0
    held_back: list[tuple[str, str]] = field(default_factory=list)  # source path, reason
    failed: list[tuple[str, str]] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)  # what was done to the images, one sentence each
    left_out: list[str] = field(default_factory=list)  # exact copies of a file that was saved
    notes: list[str] = field(default_factory=list)  # what to know before using the result
    counts: dict[str, tuple[int, int]] = field(default_factory=dict)  # part -> groups, series
    stopped: bool = False
    link_table: Path | None = None


def nothing(done: int, total: int) -> None: ...


def never() -> bool:
    return False


# ---------------------------------------------------------------- names


def safe_name(value: str, fallback: str) -> str:
    """A folder name that works on every system. If characters had to go, a short code keeps names apart."""
    value = unicodedata.normalize("NFC", value).strip()
    name = re.sub(r'[<>:"/\\|?*^\x00-\x1f]+', " ", value)
    name = re.sub(r"\s+", " ", name).strip(" .")
    if not name:
        return fallback if not value else f"{fallback} {tag(value)}"
    if re.fullmatch(r"(?i)con|prn|aux|nul|com\d|lpt\d", name):
        name += "_"
    if len(name) > 60:
        name = name[:52].rstrip()
        return f"{name} {tag(value)}"
    return name if name == value or "/" not in value and "\\" not in value else f"{name} {tag(value)}"


def tag(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:4]


def new_folder(parent: str | os.PathLike, name: str) -> Path:
    """A folder that does not exist yet. Existing copies are never written into."""
    base = Path(parent) / name
    number, folder = 2, base
    while folder.exists() or folder.with_name(folder.name + " (incomplete)").exists():
        folder, number = base.with_name(f"{name} {number}"), number + 1
    return folder


def check_target(library: Library, parent: str | os.PathLike, needed: int) -> None:
    parent = Path(parent).resolve()
    if not parent.is_dir():
        raise ValueError("Choose a folder that exists.")
    root = Path(library.root).resolve()
    if parent == root or root in parent.parents:
        raise ValueError("Choose a place outside the scanned folder, so that the original stays as it is.")
    free = shutil.disk_usage(parent).free
    if free < needed * 1.05:
        raise ValueError(f"Not enough space there: {needed / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free.")


# ---------------------------------------------------------------- sorted copy


def plan_sorted(series: Iterable[Series], photos: Iterable[Photo]) -> list[tuple[str, str]]:
    """(source, path inside the copy) for every file. Copies of the same image are left out."""
    plan, taken = [], set()

    def add(source: str, folder: str, name: str, suffix: str) -> None:
        target, number = f"{folder}/{name}{suffix}", 2
        while target.casefold() in taken:  # macOS and Windows ignore case in names
            target, number = f"{folder}/{name} ({number}){suffix}", number + 1
        taken.add(target.casefold())
        plan.append((source, target))

    folders: dict[str, str] = {}
    for s in series:
        study = f"{s.date or 'No date'} {s.get('StudyDescription')}".strip()
        number = s.get("SeriesNumber")
        path = "/".join(
            (
                "Scans",
                safe_name(s.modality, "Unknown type"),
                safe_name(s.patient, "No patient ID"),
                safe_name(study, "Study"),
                safe_name(f"{int(number):03d} {s.name}" if number.isdigit() else s.name, "Series"),
            )
        )
        # Two different series can have equal names: keep them in separate folders.
        folder, count = path, 2
        while folders.setdefault(folder.casefold(), s.uid) != s.uid:
            folder, count = f"{path} ({count})", count + 1
        if s.modality == "NIfTI":
            name = os.path.basename(s.first.path)
            suffix = ".nii.gz" if name.lower().endswith(".gz") else ".nii"
            add(
                s.first.path,
                "/".join(("Scans/NIfTI", safe_name(s.patient, "No patient"))),
                safe_name(name[: -len(suffix)], "volume"),
                suffix,
            )
            continue
        digits = max(4, len(str(len(s.images))))
        for index, image in enumerate(s.images, 1):
            add(image.path, folder, f"{index:0{digits}d}", ".dcm")
    for p in photos:
        if any(f.code == "copy" for f in p.findings):
            continue
        folder = f"Photos/{p.taken[:4]}/{p.taken[:7]}" if p.taken else "Photos/No date"
        name, suffix = os.path.splitext(os.path.basename(p.path))
        add(p.path, folder, safe_name(name, "photo"), suffix.lower())
    return plan


def exact_copies(series: Iterable[Series], photos: Iterable[Photo]) -> tuple[list[str], list[tuple[Series, str]]]:
    """(files that are equal byte by byte to a saved one, files that only looked equal).

    The scan compares headers and pixel samples. Before a file is left out for good, it is read in full:
    a copy with one flipped bit is not a copy.
    """
    same, different = [], []
    for s in series:
        originals = {i.uid: i.path for i in reversed(s.images)}
        for image in s.copies:
            digest = file_digest(image.path)
            if digest and digest == file_digest(originals[image.uid]):
                same.append(image.path)
            else:
                different.append((s, image.path))
    return same + [p.path for p in photos if any(f.code == "copy" for f in p.findings)], different


def save_sorted(
    library: Library, series: list[Series], photos: list[Photo], parent: str | os.PathLike, progress: Progress = nothing,
    stop: Callable[[], bool] = never,
) -> Result:  # fmt: skip
    plan = plan_sorted(series, photos)
    check_target(library, parent, sum(s.size for s in series) + sum(p.size for p in photos))
    result = Result(new_folder(parent, f"clapeg copy {date.today()}"))
    result.left_out, different = exact_copies(series, photos)
    folders = {source: target.rsplit("/", 1)[0] for source, target in plan}
    for number, (s, path) in enumerate(different, 1):
        plan.append((path, f"{folders[s.first.path]}/differs {number:04d}.dcm"))
    work = result.folder.with_name(result.folder.name + " (incomplete)")
    work.mkdir()

    def one(item: tuple[str, str]) -> tuple[str, str, str, int, str]:
        source, target = item
        if stop():
            return source, target, "", 0, ""
        try:
            digest, size = copy_checked(source, work / target)
            return source, target, digest, size, ""
        except (OSError, ValueError) as error:
            return source, target, "", 0, getattr(error, "strerror", None) or str(error)

    rows = []
    with ThreadPoolExecutor(4) as pool:
        for done, (source, target, digest, size, error) in enumerate(pool.map(one, plan), 1):
            if error:
                result.failed.append((source, error))
            elif digest:
                rows.append((target, digest, size, source))
                result.saved += 1
            progress(done, len(plan))
    result.stopped = stop() and result.saved < len(plan)
    header = [f"clapeg {__version__}", f"copied {now_utc()}", f"from {library.root}"]
    write_csv(work / "files.csv", ["file", "sha256", "bytes", "original"], rows, header)
    if result.left_out:
        write_csv(work / "left out.csv", ["exact copy, not saved again"], [[path] for path in result.left_out])
    finish(work, result)
    return result


def copy_checked(source: str, target: Path) -> tuple[str, int]:
    """Copy, then read the copy back from disk and compare checksums."""
    target.parent.mkdir(parents=True, exist_ok=True)
    digest, size = hashlib.sha256(), 0
    try:
        with open(source, "rb") as src, open(target, "xb") as dst:
            while block := src.read(BLOCK):
                digest.update(block)
                dst.write(block)
                size += len(block)
        shutil.copystat(source, target)
        with open(target, "rb") as written:
            if hashlib.file_digest(written, "sha256").hexdigest() != digest.hexdigest():
                raise ValueError("The copy differs from the original. Check the drive.")
    except (OSError, ValueError):
        target.unlink(missing_ok=True)  # never leave half a file that looks like a whole one
        raise
    return digest.hexdigest(), size


def finish(work: Path, result: Result) -> None:
    """Only a complete copy gets the final name; a stopped one keeps '(incomplete)' in it."""
    if result.stopped:
        result.folder = work
    else:
        work.rename(result.folder)


# ---------------------------------------------------------------- copy without patient details


def hold_back(series: Series) -> str:
    """Reason why a series cannot be cleaned at all."""
    if series.get("SOPClassUID").startswith(DOCUMENTS) or series.modality in ("SR", "DOC"):
        return "Reports and documents contain free text that cannot be cleaned safely."
    return ""


def hides_text(series: Series) -> bool:
    """Types of image that usually carry writing are cleaned one by one, even if the file claims there is none."""
    return bool(burned_in(series.images)) or series.modality in OFTEN_BURNED_IN


def is_head(series: Series) -> bool | None:
    """True or False if the file says so; None if it does not."""
    if series.modality not in ("MR", "CT", "PT", "NIfTI"):
        return False
    said = regions_in(f"{series.get('BodyPartExamined')} {series.get('StudyDescription')} {series.name}")
    return "head" in said if said else None


def _look(job: tuple[str, list]):
    """Runs in a worker process, before cleaning: ("face", ...) aligns a head, ("text", ...) looks for writing."""
    from clapeg.pixels import load_slice
    from clapeg.visible import align_head, written_on_all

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


def prepare_images(series: list[Series], hide_faces: bool, stop: Callable[[], bool], progress: Progress) -> tuple[dict, dict, list]:
    """(series -> alignment of the head, series -> reason to hold it back, series without a recognisable head).

    Keys are series IDs with patient.
    """
    unclear: list[Series] = []
    alignments: dict[tuple[str, str], object] = {}
    reasons: dict[tuple[str, str], str] = {}
    jobs: list[tuple[str, list]] = []
    meant: list[list[Series]] = []
    frames: dict[tuple, list[Series]] = defaultdict(list)
    for s in series:
        if hides_text(s) or not s.get("Rows"):
            continue  # cleaned image by image
        shown = frames_of([i for i in s.images if not i.damaged])
        if s.modality != "NIfTI" and shown and "MOSAIC" not in s.get("ImageType").upper():  # rows of small brains look like lines of text
            jobs.append(("text", [shown[len(shown) * q // 4] for q in ((1, 2, 3) if len(shown) > 3 else (0,))]))
            meant.append([s])
        head = is_head(s)
        if not hide_faces or head is False:
            continue
        if s.modality == "NIfTI":
            if s.name.casefold() not in ("seg", "mask", "label", "labels"):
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
            elif found is not None and found.reliable:
                alignments[key] = found
            elif is_head(s):
                reasons[key] = "The face could not be removed reliably."
            else:
                unclear.append(s)
        progress(done, len(jobs))
    return alignments, reasons, unclear


_coder = _options = None


def _start_worker(secret: bytes, options) -> None:
    global _coder, _options
    from clapeg.deid import Coder

    _coder, _options = Coder(secret), options


def _clean_one(job: tuple) -> tuple[str, str, str, int, str]:
    """Runs in a worker process: (source, target, digest, places covered, problem)."""
    from clapeg.deid import LeakError, clean_dicom, clean_photo

    source, target, kind, cover_text, alignment = job
    covered = 0
    try:
        if kind == "photo":
            data, suffix, covered = clean_photo(source, _options.hide_faces)
            target += suffix
        elif is_nifti(source):
            data = clean_nifti(source, alignment)
        else:
            data, cleaned = clean_dicom(source, _coder, _options, cover_text, alignment)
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
    from clapeg.deid import Coder, Options, safe_description

    options = options or Options()
    check_target(library, parent, sum(s.size for s in series) + sum(p.size for p in photos))
    coder = Coder.for_project(options.project)
    result = Result(new_folder(parent, f"clapeg copy without patient details {date.today()}"))
    work = result.folder.with_name(result.folder.name + " (incomplete)")
    work.mkdir()

    jobs: list[tuple] = []
    patients: dict[str, tuple[str, str]] = {}
    studies: dict[str, list[str]] = defaultdict(list)  # code -> its studies, in order
    numbers: Counter[str] = Counter()  # code -> series so far
    alignments, reasons, unclear = prepare_images(series, options.hide_faces, stop, progress)
    without_face = 0
    for s in series:
        if reason := hold_back(s) or reasons.get((s.uid, s.patient), ""):
            result.held_back += [(i.path, reason) for i in s.images]
            continue
        code = coder.patient(s.patient or s.get("StudyInstanceUID") or s.first.uid or s.first.path)
        patients[code] = (s.patient, s.get("PatientName"))
        if (study := s.get("StudyInstanceUID")) not in studies[code]:
            studies[code].append(study)
        numbers[code] += 1
        alignment, cover_text = alignments.get((s.uid, s.patient)), hides_text(s)
        without_face += alignment is not None and not alignment.brain_only
        if s.modality == "NIfTI":
            name = safe_description(s.name).replace(" ", "_") or "volume"
            target = work / f"Scans/NIfTI/{code}/{numbers[code]:03d}_{name}.nii.gz"
            jobs.append((s.first.path, str(target), "nifti", False, alignment))
            continue
        place = f"study {studies[code].index(study) + 1}/series {numbers[code]:03d}"
        folder = f"Scans/{safe_name(s.modality, 'Unknown type')}/{code}/{place}"
        for index, image in enumerate(s.images, 1):
            if image.damaged:
                result.held_back.append((image.path, f"{image.damaged}."))
            else:
                jobs.append((image.path, str(work / folder / f"{index:04d}.dcm"), "dicom", cover_text, alignment))
    unique = [p for p in photos if not any(f.code == "copy" for f in p.findings)]
    for index, p in enumerate(unique, 1):
        if p.format in ("RAW", "GIF") or p.damaged:
            result.held_back.append((p.path, f"{p.damaged}." if p.damaged else f"{p.format} photos cannot be cleaned safely."))
        else:
            jobs.append((p.path, str(work / "Photos" / f"photo {index:05d}"), "photo", False, None))

    rows = []
    cleaned = in_workers(_clean_one, jobs, stop, _start_worker, (coder.secret, options))
    text_in = faces_in = 0
    for done, (source, target, digest, covered, problem) in enumerate(cleaned, 1):
        if problem.startswith("HELD "):
            result.held_back.append((source, problem[5:] + "."))
        elif problem:
            result.failed.append((source, problem))
        else:
            rows.append((Path(target).relative_to(work).as_posix(), digest))
            result.saved += 1
            is_photo = target.endswith((".jpg", ".png", ".bmp"))
            faces_in, text_in = faces_in + (is_photo and covered > 0), text_in + (not is_photo and covered > 0)
        progress(done, len(jobs))
    result.stopped = stop() and result.saved + len(result.failed) < len(jobs)
    bare = sum(a.brain_only for a in alignments.values())
    for count, text in (
        (bare, f"{plural(bare, 'head scan')} had no skull and no face any more."),
        (len(unclear), f"No head was recognised in {plural(len(unclear), 'volume')}, so nothing was removed there. Look at them."),
        (text_in, f"Writing was blacked out in {plural(text_in, 'image')}."),
        (without_face, f"The face was removed from {plural(without_face, 'head scan')}. The brain was not touched."),
        (faces_in, f"Faces were covered in {plural(faces_in, 'photo')}."),
    ):
        if count:
            result.changed.append(text)
    # No original names or paths in here: this file travels with the copy.
    write_csv(work / "files.csv", ["file", "sha256"], sorted(rows))
    result.left_out, different = exact_copies(series, photos)
    result.held_back += [(path, "Differs from another file with the same ID.") for _, path in different]
    if patients:
        result.link_table = save_link_table(options.project, patients)
    finish(work, result)
    return result


def in_workers(
    function: Callable, jobs: list, stop: Callable[[], bool], start: Callable = nothing, arguments: tuple = (0, 0), fewest: int = 200
):  # fmt: skip
    """Results of function(job) in order, computed in several processes when that is worth it."""
    workers = min(os.cpu_count() or 2, 8)
    if len(jobs) < fewest or workers < 2:
        start(*arguments)
        for job in jobs:
            if stop():
                return
            yield function(job)
        return
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context, initializer=start, initargs=arguments) as pool:
        for first in range(0, len(jobs), 512):  # in portions, so that Stop works quickly
            if stop():
                return
            yield from pool.map(function, jobs[first : first + 512], chunksize=8)


def save_link_table(project: str, patients: dict[str, tuple[str, str]]) -> Path:
    """Which code belongs to which patient. Kept on this computer only, never next to the copy."""
    name = re.sub(r"[^\w-]+", "_", project)
    path = cache_folder() / f"{name} patients.csv"
    known = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8-sig") as stream:
            known = {row["code"]: (row["patient ID"], row["name"]) for row in csv.DictReader(stream)}
    known |= {code: tuple(cell(v) for v in person) for code, person in patients.items()}
    write_csv(path, ["code", "patient ID", "name"], sorted((c, *p) for c, p in known.items()))
    path.chmod(0o600)
    return path


# ---------------------------------------------------------------- tables


def cell(value: object) -> object:
    """Text that a spreadsheet would run as a formula is stored as text."""
    if isinstance(value, str) and value[:1] in "=+-@\t\r" and value and not re.fullmatch(r"[-+]?[\d.\\eE+-]+", value):
        return "'" + value
    return value


def write_csv(path: str | os.PathLike, header: list[str], rows: Iterable[Iterable], notes: Iterable[str] = ()) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:  # the mark makes Excel read ą, è, ö
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows([cell(v) for v in row] for row in rows)
    if notes:
        Path(path).with_suffix(".txt").write_text("\n".join(notes) + "\n", encoding="utf-8")


def save_series_table(series: Iterable[Series], path: str | os.PathLike) -> None:
    fields = [k for k in KEYS if k not in ("Patient", "Modality", "BodyPartExamined", "ImagePositionPatient")]
    header = ["patient", "study date", "type", "body part", "study", "series number", "series", "images", "slices missing"]
    header += ["problems", "notes", "bytes", *fields, "folder"]
    write_csv(
        path,
        header,
        (
            [
                s.patient, s.date, s.modality, s.body_part, s.get("StudyDescription"), s.get("SeriesNumber"), s.name,
                len(s.images), missing_slices(s), " ".join(f.text for f in s.findings if f.level == "problem"),
                " ".join(f.text for f in s.findings if f.level != "problem"), s.size, *(s.get(KEYS[k]) for k in fields),
                os.path.dirname(s.first.path),
            ]
            for s in series
        ),
    )  # fmt: skip


def save_image_table(series: Iterable[Series], path: str | os.PathLike, statistics: bool = False, progress: Progress = nothing) -> None:
    """One row per DICOM file, with all fields in KEYS and optionally the pixel statistics."""
    from clapeg.config import STATISTICS
    from clapeg.dicom_metadata import pixel_statistics

    pairs = [(s, i) for s in series for i in s.images]

    def rows():
        for done, (_, image) in enumerate(pairs, 1):
            values = {"ImagePositionPatient": "\\".join(f"{v:g}" for v in image.position or ())}
            row = [image.path, *(values.get(k, image.get(k)) for k in KEYS.values()), image.number, image.uid]
            if statistics:
                found = pixel_statistics(image.path)
                row += [found.get(name, "") for name in STATISTICS]
            progress(done, len(pairs))
            yield row

    write_csv(path, ["file", *KEYS, "InstanceNumber", "SOPInstanceUID", *(STATISTICS if statistics else ())], rows())


def save_photo_table(photos: Iterable[Photo], path: str | os.PathLike) -> None:
    names = ["Artist", "Copyright", "Description", "Keywords", "Lens", "Exposure", "Aperture", "ISO", "Focal length", "Software"]
    header = ["file", "taken", "file date", "camera", "width", "height", "format", "bytes", "latitude", "longitude"]
    write_csv(
        path,
        [*header, *(n.lower() for n in names), "remarks"],
        (
            [p.path, p.taken, p.file_date, p.camera, p.width, p.height, p.format, p.size, p.latitude, p.longitude,
             *(p.info.get(n, "") for n in names), " ".join(f.text for f in p.findings)]
            for p in photos
        ),
    )  # fmt: skip


def held_back_table(result: Result, path: str | os.PathLike) -> None:
    write_csv(path, ["file", "reason"], [*result.held_back, *result.failed])
