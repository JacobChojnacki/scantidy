"""Measure scantidy on real public data. Every number in docs/results.md comes from here.

benchmarks/fetch.sh DATA
uv run python benchmarks/measure.py DATA [volumes contours headers writing faces lookalikes speed]
"""

from __future__ import annotations

import io
import json
import re
import sys
import tempfile
import time
import warnings

from collections import Counter
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import pydicom

from PIL import Image as Pillow
from PIL import ImageDraw, ImageFont

from scantidy.clean.codes import Coder
from scantidy.clean.dicom import LeakError, clean_dicom
from scantidy.clean.header import Options
from scantidy.clean.heads import align_head
from scantidy.clean.volumes import empty_face
from scantidy.clean.writing import find_text
from scantidy.learn.recognise import find_equal, look
from scantidy.read.build import build
from scantidy.read.header import open_dicom
from scantidy.read.masks import CONTOURS, contours_in, volume_of
from scantidy.read.nifti import TYPES, Header, open_file
from scantidy.read.pixels import load_slice
from scantidy.read.volumes import load_volume, scan_geometry
from scantidy.save.workers import in_workers
from scantidy.scan import scan

NO_DICOM = {"MedNIST", "brain-tumor-classification-dataset", "covid-chestxray-dataset", "opencv_zoo", "yunet"}


def collections(data: Path) -> list[Path]:
    return sorted(p for p in data.iterdir() if p.is_dir() and p.name not in NO_DICOM)


def never() -> bool:
    return False


# ---- volumes: the same voxels at the same place as dcm2niix, the reference converter


def volumes(data: Path) -> dict:
    counts: Counter[str] = Counter()
    for folder in sorted(data.glob("dcm_qa*")):
        references = []
        for path in folder.glob("Ref/**/*.nii*"):
            with open_file(str(path)) as stream:
                content = stream.read()
            header = Header(content)
            if header.code in TYPES:
                voxels = np.frombuffer(content, np.dtype(header.order + TYPES[header.code]), int(np.prod(header.shape)), header.offset)
                references.append((voxels.reshape(header.shape, order="F"), header))
        for series in scan(folder / "In", remember=False).series:
            if series.modality not in ("MR", "CT", "PT") or not series.get("Rows"):
                continue
            try:
                built = build(series)
            except ValueError:
                counts["refused, with the reason"] += 1
                continue
            for volume in built:
                found = {compare(volume, *reference) for reference in references}
                counts[next((k for k in ("same", "same place, other scale", "different") if k in found), "no reference")] += 1
    return dict(counts)


def compare(volume, voxels: np.ndarray, header: Header) -> str:
    here, there = np.array(volume.voxels.shape[:3]), np.array(header.shape[:3])
    if sorted(here) != sorted(there):
        return "other size"
    across = np.linalg.inv(header.affine) @ volume.affine
    points = np.stack(np.meshgrid(*[np.arange(0, n, max(1, n // 24)) for n in here], indexing="ij"), -1).reshape(-1, 3)
    moved = points @ across[:3, :3].T + across[:3, 3]
    index = np.round(moved).astype(int)
    if np.abs(moved - index).max() > 0.03 or (index < 0).any() or (index >= there).any():
        return "other place"
    mine = volume.voxels[(*points.T, 0)] if volume.voxels.ndim > 3 else volume.voxels[tuple(points.T)]
    times = range(voxels.shape[3]) if voxels.ndim > 3 else [None]
    best = "different"
    for t in times:
        theirs = voxels[tuple(index.T)] if t is None else voxels[(*index.T, t)]
        a, b = mine.astype(float), theirs.astype(float) * header.slope + header.shift
        if np.abs(a - b).max() <= 1e-3 * (np.ptp(b) + 1e-9):
            return "same"
        if np.ptp(a) and np.ptp(b) and np.corrcoef(a, b)[0, 1] > 0.9999:
            best = "same place, other scale"
    return best


# ---- contours: volumes compared with those the planning systems stored themselves


def contours(data: Path) -> dict:
    seen, structures, files = set(), [], 0
    for path in data.rglob("*"):
        if not path.is_file() or ".git" in path.parts or path.stat().st_size < 2000:
            continue
        try:
            head = pydicom.dcmread(path, force=True, specific_tags=["SOPClassUID"], stop_before_pixels=True)
            if head.get("SOPClassUID") != CONTOURS:
                continue
            dataset = pydicom.dcmread(path, force=True)
        except Exception:
            continue
        files += 1
        stored = {int(r.ROINumber): float(r.ROIVolume) for r in dataset.get("StructureSetROISequence") or [] if r.get("ROIVolume")}
        for number, name, _, curves in contours_in(dataset):
            if curves and stored.get(number, 0) >= 5 and (name, stored[number]) not in seen:
                seen.add((name, stored[number]))
                structures.append(abs(volume_of(curves) - stored[number]) / stored[number])
    return {
        "structure sets": files, "structures of 5 ml or more with a stored volume": len(structures),
        "median difference": f"{median(structures):.2%}", "within 1 %": sum(d < 0.01 for d in structures), "within 5 %": sum(d < 0.05 for d in structures),
    }  # fmt: skip


# ---- headers: a known person is written into real files; nothing of her may be left

PERSON = {
    "PatientName": "Zielinska^Wanda", "PatientID": "MRN7734512", "PatientBirthDate": "19610917", "PatientAddress": "Kwiatowa 7, Olsztyn",
    "PatientTelephoneNumbers": "+48 601 234 987", "InstitutionName": "Szpital Kolejowy", "ReferringPhysicianName": "Brzeczek^Jan",
    "OperatorsName": "Zielinska-Nowak^Ewa", "AccessionNumber": "ACC991177", "StudyID": "MRN7734512", "StationName": "OLSZTYN3",
    "StudyDescription": "Kontrola Zielinska Wanda 1961", "SeriesDescription": "AX T1 ZIELINSKA", "ProtocolName": "Brzeczek protocol",
    "ImageComments": "Pani Wanda Zielinska, tel. 601 234 987", "PatientComments": "MRN7734512 mother of E. Zielinska",
    "RequestedProcedureDescription": "for dr Brzeczek", "DeviceSerialNumber": "SN-884422", "AdditionalPatientHistory": "Zielinska: fall",
}  # fmt: skip
SECRETS = [
    "zielinska",
    "wanda",
    "mrn7734512",
    "19610917",
    "kwiatowa",
    "olsztyn",
    "601 234",
    "kolejowy",
    "brzeczek",
    "acc991177",
    "sn-884422",
]


def _clean(path: str) -> list[tuple[str, str]]:
    warnings.simplefilter("ignore")
    try:
        dataset = open_dicom(path)
        for name, value in PERSON.items():
            setattr(dataset, name, value)
        block = dataset.private_block(0x0011, "SCANTIDY TEST", create=True)
        block.add_new(0x01, "LO", "Zielinska Wanda MRN7734512")
        inside = pydicom.Dataset()
        inside.ScheduledProcedureStepDescription, inside.RequestedProcedureID = "Zielinska head", "MRN7734512"
        dataset.RequestAttributesSequence = pydicom.Sequence([inside])
        dataset.file_meta.SourceApplicationEntityTitle = "OLSZTYN3"
        planted = io.BytesIO()
        dataset.save_as(planted, enforce_file_format=False)
        source = Path(tempfile.gettempdir()) / f"planted-{abs(hash(path))}.dcm"
        source.write_bytes(planted.getvalue())
    except Exception:
        return []  # the file cannot even be written again unchanged
    results = []
    for research in (False, True):
        try:
            data, _ = clean_dicom(str(source), Coder(b"m" * 32), Options(research=research))
            text = data.lower().decode("latin-1")
            left = [s for s in SECRETS if s in text]
            after = pydicom.dcmread(io.BytesIO(data))
            one, two = (d.get("PixelData") or b"" for d in (after, dataset))
            same = one[: len(two)] == two and len(one) - len(two) in (0, 1)  # an odd length is filled up with one zero
            results.append(("leak" if left else "clean" if same else "pixels changed", f"{path} {left}"))
        except LeakError as error:
            results.append(("held back", f"{path} {error}"))
        except Exception as error:
            results.append(("failed", f"{path} {type(error).__name__} {error}"))
    source.unlink()
    return results


def headers(data: Path) -> dict:
    jobs = []
    for folder in collections(data):
        for series in scan(folder, remember=False).series:
            if not series.is_volume and series.modality not in ("Slide", "SR", "DOC"):
                jobs += [series.images[k].path for k in sorted({0, len(series.images) // 2, len(series.images) - 1})]
    counts: Counter[str] = Counter()
    for result in in_workers(_clean, jobs, never):
        for outcome, note in result:
            counts[outcome] += 1
            if outcome != "clean" and counts[outcome] <= 5:
                print("   ", outcome, note[:200])
    return {"files": len(jobs), "secrets per file": len(SECRETS), **counts}


# ---- writing: names drawn on real images


def _pictures(data: Path, most: int = 900) -> list[tuple[str, np.ndarray]]:
    """Real frames of many kinds of scanner, and chest X-rays; never two of one series."""
    random, found = np.random.default_rng(3), []
    for folder in collections(data):
        for series in scan(folder, remember=False).series:
            if series.is_mask or series.is_volume or series.modality in ("Slide", "SM") or int(series.get("Rows") or 0) < 200:
                continue
            try:
                piece = load_slice(series.images[len(series.images) // 2].path)
            except Exception:
                continue
            found.append((series.modality, shown(piece)))
    xrays = sorted((data / "covid-chestxray-dataset" / "images").glob("*.*"))
    for k in random.permutation(len(xrays))[: max(0, most - len(found))]:
        picture = cv2.imread(str(xrays[k]))
        if picture is not None and min(picture.shape[:2]) >= 300:
            scale = min(1.0, 1500 / max(picture.shape[:2]))
            found.append(("chest X-ray", cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)[..., ::-1]))
    return found


def shown(piece) -> np.ndarray:
    if piece.colour:
        return np.ascontiguousarray(piece.values)
    grey = np.clip((piece.values - piece.centre) / piece.width + 0.5, 0, 1) * 255
    return np.repeat((255 - grey if piece.inverted else grey).astype(np.uint8)[..., None], 3, axis=2)


NAMES = "KOWALSKA ANNA|Nowak^Jan|SMITH, JOHN|Müller, Eva|WISNIEWSKI PIOTR|Rossi Maria|O'Brien Sean|LI WEI|García López|Zielinska W.".split(
    "|"
)


def _write_and_find(job) -> tuple[str, int, float, float]:
    kind, picture, seed = job
    random = np.random.default_rng(seed)
    height, width = picture.shape[:2]
    size = int(np.clip(height * random.uniform(0.018, 0.045), 11, 60))
    lines = [
        str(random.choice(NAMES)),
        f"ID {random.integers(10**5, 10**8)}",
        f"{random.integers(1, 29):02d}.{random.integers(1, 13):02d}.{random.integers(1935, 2015)}",
    ]
    text = "\n".join(lines[: random.integers(1, 4)])
    canvas = Pillow.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size)
    box = draw.multiline_textbbox((0, 0), text, font=font)
    room = max(1, width - box[2] - 8), max(1, height - box[3] - 8)
    corner = random.random() < 0.7
    x = int(random.choice([6, room[0]]) if corner else random.integers(4, room[0] + 4))
    y = int(random.choice([6, room[1]]) if corner else random.integers(4, room[1] + 4))
    draw.multiline_text((x, y), text, fill=255, font=font)
    ink = np.asarray(canvas) / 255.0
    style = random.choice(["white", "grey", "yellow", "boxed"])
    colour = {"white": (255, 255, 255), "grey": (190, 190, 190), "yellow": (255, 230, 60), "boxed": (0, 0, 0)}[style]
    image = picture.astype(float)
    before = sum((r - a) * (b - t) for a, t, r, b in find_text(picture)) / (height * width)
    if style == "boxed":
        image[y : y + box[3] + 6, x : x + box[2] + 6] = 255
    image = (image * (1 - ink[..., None]) + np.array(colour) * ink[..., None]).astype(np.uint8)
    if random.random() < 0.5:  # stored as JPEG, as ultrasound often is
        image = cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1], cv2.IMREAD_COLOR)
    covered = np.zeros((height, width), bool)
    for left, top, right, bottom in find_text(image):
        covered[top:bottom, left:right] = True
    marked = ink > 0.5
    return kind, size, float(covered[marked].mean()), before


def writing(data: Path) -> dict:
    pictures = _pictures(data)
    jobs = [(kind, picture, 10 * k + turn) for k, (kind, picture) in enumerate(pictures) for turn in range(2)]
    found = list(in_workers(_write_and_find, jobs, never))
    shares = np.array([f[2] for f in found])
    sizes = np.array([f[1] for f in found])
    kinds = Counter(f[0] for f in found)
    return {
        "images": len(pictures), "texts drawn": len(found), "kinds": dict(kinds.most_common()),
        "completely covered (95 % of the ink)": f"{(shares >= 0.95).mean():.1%}", "at least half covered": f"{(shares >= 0.5).mean():.1%}",
        "missed completely": f"{(shares < 0.05).mean():.1%}",
        "letters under 14 pixels: covered": f"{(shares[sizes < 14] >= 0.95).mean():.1%} of {(sizes < 14).sum()}",
        "letters of 14 pixels or more: covered": f"{(shares[sizes >= 14] >= 0.95).mean():.1%} of {(sizes >= 14).sum()}",
        "blacked out without need, median share of the image": f"{median(f[3] for f in found):.2%}",
    }  # fmt: skip


# ---- faces: a face finder that scantidy does not use looks at the head from the front, before and after

HEADS = r"(?i)CT_Philips|CT_AVM|CT_Electrodes|CT_pitch|MR_Gd|chris_(PD|t1|t2)|MR-head|MR-brain|CT-brain|DZ-|RegLib_C01|t1|mprage|mp-rage|space|head"


def surface(voxels: np.ndarray, grid, turn: float) -> np.ndarray:
    """The skin as seen from the front, lit from above, one pixel per millimetre."""
    import SimpleITK as sitk

    image = sitk.GetImageFromArray(voxels.transpose(2, 1, 0).astype(np.float32))
    origin, spacing, direction = scan_geometry(grid)
    image.SetOrigin(origin), image.SetSpacing(spacing), image.SetDirection(direction)
    corners = [
        image.TransformContinuousIndexToPhysicalPoint([i * (n - 1) for i, n in zip(c, image.GetSize())]) for c in np.ndindex(2, 2, 2)
    ]
    centre = np.mean(corners, axis=0)
    size = 280
    rotate = sitk.Euler3DTransform(centre.tolist(), 0.0, 0.0, turn)
    low = float(voxels.min())
    sampled = sitk.GetArrayFromImage(
        sitk.Resample(image, [size] * 3, rotate, sitk.sitkLinear, (centre - size / 2).tolist(), [1.0] * 3, np.eye(3).ravel().tolist(), low)
    )  # z, y (to the back), x
    smooth = cv2.GaussianBlur(sampled.reshape(size, -1), (1, 1), 0).reshape(sampled.shape)
    high = float(np.percentile(smooth[smooth > low + 1e-3], 90)) if (smooth > low + 1e-3).any() else low + 1
    limit = -400.0 if low < -500 else low + 0.13 * (high - low)
    solid = smooth > limit
    depth = np.where(solid.any(axis=1), solid.argmax(axis=1), size).astype(np.float32)
    depth = cv2.GaussianBlur(depth, (5, 5), 0)
    across, down = np.gradient(depth, axis=1), np.gradient(depth, axis=0)
    light = 1 / np.sqrt(1 + across**2 + down**2)
    shade = np.where(depth < size - 1, np.clip(light * 235 + down * 12, 0, 255), 0).astype(np.uint8)
    return cv2.resize(shade[::-1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)


def face_score(picture: np.ndarray, model: str) -> float:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    finder = cv2.FaceDetectorYN.create(model, "", (picture.shape[1], picture.shape[0]), 0.3, 0.3, 50)
    _, faces = finder.detect(cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR))
    return 0.0 if faces is None else float(faces[:, -1].max())


def _face(job) -> tuple[str, str, float, float, list[np.ndarray]]:
    path, model = job
    name = Path(path).name
    voxels, grid = load_volume(path)
    if min(voxels.shape) < 20 or voxels.dtype.kind not in "iuf":
        return name, "too small", 0, 0, []
    voxels = np.nan_to_num(np.asarray(voxels, np.float32) * grid.slope + grid.shift)
    before = [surface(voxels, grid, turn) for turn in (-0.35, 0.0, 0.35)]
    alignment = align_head(voxels.transpose(2, 1, 0), *scan_geometry(grid))
    if not alignment.reliable:
        return name, "held back", max(face_score(p, model) for p in before), 0, before[1:2]
    if alignment.brain_only:
        return name, "no skull", max(face_score(p, model) for p in before), 0, before[1:2]
    cleaned = voxels.copy()
    empty_face(cleaned, grid.affine, alignment)
    after = [surface(cleaned, grid, turn) for turn in (-0.35, 0.0, 0.35)]
    return name, "removed", max(face_score(p, model) for p in before), max(face_score(p, model) for p in after), [before[1], after[1]]


def faces(data: Path) -> dict:
    model = data / "yunet" / "face_detection_yunet_2023mar.onnx"
    found = [p for p in data.rglob("*") if p.name.lower().endswith((".nii", ".nii.gz", ".nrrd")) and re.search(HEADS, p.name)]
    jobs = [
        (str(p), str(model))
        for p in sorted(found, key=lambda p: p.name)
        if not re.search(r"(?i)seg|mask|152|ph\.nii|_ph|localizer|scout", p.name)
    ]
    rows, strips = [], []
    for name, state, before, after, pictures in in_workers(_face, jobs, never, fewest=2):
        rows.append((name, state, before, after))
        print(f"    {name[:44]:46}{state:12}{before:6.2f}{after:6.2f}", flush=True)
        if pictures:
            strips.append(np.hstack([*pictures, *[np.zeros_like(pictures[0])] * (2 - len(pictures))]))
    if strips:
        width = 5
        strips += [np.zeros_like(strips[0])] * (-len(strips) % width)
        cv2.imwrite(
            "/tmp/faces.png",
            cv2.resize(np.vstack([np.hstack(strips[i : i + width]) for i in range(0, len(strips), width)]), None, fx=0.35, fy=0.35),
        )
    seen = [r for r in rows if r[2] >= 0.7]
    return {
        "volumes": len(rows), "outcome": dict(Counter(r[1] for r in rows)),
        "face recognised before": len(seen), "of these: removed or held back": sum(r[1] != "no skull" for r in seen),
        "face still recognised after removal": sum(r[1] == "removed" and r[3] >= 0.7 for r in rows),
    }  # fmt: skip


# ---- lookalikes: patients known from the table of the collection


def lookalikes(data: Path) -> dict:
    import csv

    folder = data / "covid-chestxray-dataset"
    with open(folder / "metadata.csv", encoding="utf-8") as stream:
        person = {row["filename"]: row["patientid"] for row in csv.DictReader(stream)}
    paths = [p for p in sorted((folder / "images").iterdir()) if p.name in person]
    looks = list(in_workers(look, [("photo", [str(p)]) for p in paths], never))
    equal, tied, _ = find_equal(looks, never)
    across = [(paths[a].name, paths[b].name) for a, b in equal if person[paths[a].name] != person[paths[b].name]]
    for a, b in across:
        print("    same image, two patient IDs:", a, b)
    result = {
        "X-rays": len(paths),
        "patients": len(set(person.values())),
        "equal pairs": len(equal),
        "of these with two patient IDs": len(across),
    }
    brains = sorted((data / "brain-tumor-classification-dataset").rglob("*.jpg"))
    return result | {
        name: altered(files) for name, files in (("brain slices, altered copies found", brains), ("X-rays, altered copies found", paths))
    }


def altered(files: list[Path], count: int = 250) -> dict:
    """Turned, mirrored, cropped and shrunk copies, all saved again as JPEG."""
    chosen = [files[i] for i in np.random.default_rng(1).permutation(len(files))[:count]]
    changes = {
        "turned by 12 degrees": lambda v: cv2.warpAffine(
            v, cv2.getRotationMatrix2D((v.shape[1] / 2, v.shape[0] / 2), 12, 1), v.shape[::-1]
        ),
        "mirrored": lambda v: v[:, ::-1],
        "cropped to 75 %": lambda v: v[v.shape[0] // 8 : -(v.shape[0] // 8), v.shape[1] // 8 : -(v.shape[1] // 8)],
        "half the size": lambda v: cv2.resize(v, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
    }
    with tempfile.TemporaryDirectory() as folder:
        jobs = []
        for number, path in enumerate(chosen):
            picture = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            for kind, change in enumerate([lambda v: v, *changes.values()]):
                target = f"{folder}/{number}-{kind}.jpg"
                cv2.imwrite(target, change(picture), [cv2.IMWRITE_JPEG_QUALITY, 70])
                jobs.append(("photo", [target]))
        equal, tied, _ = find_equal(list(in_workers(look, jobs, never)), never)
    together, step = set(equal) | set(tied), len(changes) + 1
    return {name: f"{sum((n * step, n * step + k) in together for n in range(count))} of {count}" for k, name in enumerate(changes, 1)}


def speed(data: Path) -> dict:
    result = {}
    for folder in (*collections(data), data / "MedNIST"):
        if folder.is_dir():
            started = time.perf_counter()
            library = scan(folder, remember=False)
            result[folder.name] = f"{library.image_count + len(library.photos):,} images in {time.perf_counter() - started:.1f} s"
    return result


if __name__ == "__main__":
    place = Path(sys.argv[1]).resolve()
    sys.argv[1] = str(place)
    for name in sys.argv[2:] or ("volumes", "contours", "headers", "writing", "faces", "lookalikes", "speed"):
        begin = time.perf_counter()
        print(name, flush=True)
        print(json.dumps(globals()[name](place), indent=2, ensure_ascii=False), f"({time.perf_counter() - begin:.0f} s)", flush=True)
