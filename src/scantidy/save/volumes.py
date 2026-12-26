"""Each scan as one volume (NIfTI, NRRD, MetaImage or NumPy), with its segmentation on the same grid: what training code expects.

Patients get codes, as in the copy without patient details, and nothing from the original header is written.
"""

from __future__ import annotations

import json
import os
import re

from collections import Counter
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np

from scantidy.clean.codes import Coder
from scantidy.clean.header import Options
from scantidy.clean.heads import Alignment, align_head
from scantidy.clean.volumes import face_region
from scantidy.clean.words import safe_description
from scantidy.model import Library, Photo, Series, plural
from scantidy.read.build import Volume, build
from scantidy.read.labels import structures_of
from scantidy.read.masks import load_mask, stack_layers
from scantidy.read.volumes import load_volume
from scantidy.save.files import Result, check_target, finish, never, new_folder, nothing
from scantidy.save.formats import AS_SCANNED, USUAL, orientation_of, read_format, read_orientation, turned, write_volume
from scantidy.save.private import is_head
from scantidy.save.tables import facts_to_share, save_fact_table, write_csv
from scantidy.save.workers import in_workers
from scantidy.scan import Progress

FACTS = {
    "type": "Modality", "field strength (T)": "MagneticFieldStrength", "repetition time (ms)": "RepetitionTime",
    "echo time (ms)": "EchoTime", "tube voltage (kV)": "KVP", "kernel": "ConvolutionKernel", "manufacturer": "Manufacturer",
    "scanner": "ManufacturerModelName", "sex": "PatientSex",
}  # fmt: skip
SCANS = ("CT", "MR", "PT", "NM", "RTDOSE")


def save_volumes(
    library: Library, series: list[Series], photos: list[Photo], parent: str | os.PathLike, options: Options | None = None,
    progress: Progress = nothing, stop: Callable[[], bool] = never, ending: str = USUAL,
    orientation: str = AS_SCANNED,
) -> Result:  # fmt: skip
    from scantidy.save.private import remember_person, save_link_table

    ending, orientation, options = read_format(ending), read_orientation(orientation), options or Options()
    check_target(library, parent, 2 * sum(s.size for s in series))
    coder = Coder.for_project(options.project)
    result = Result(new_folder(parent, f"scantidy volumes {date.today()}"))
    work = result.folder.with_name(result.folder.name + " (incomplete)")
    work.mkdir()

    wanted = facts_to_share(library, options.facts)
    patients: dict[str, tuple[str, str]] = {}
    codes: dict[str, str] = {}
    numbers: Counter[str] = Counter()
    jobs, facts = [], []
    for s in series:
        if s.is_mask or not (s.is_volume or s.modality in SCANS):
            continue
        code = coder.patient(library.person(s) or s.get("StudyInstanceUID") or s.first.uid or s.first.path)
        remember_person(patients, code, s)
        codes[code] = library.person(s)
        numbers[code] += 1
        name = re.sub(r"\W+", "_", safe_description(s.name)).strip("_")
        name = name if re.search("[A-Za-z]", name) else s.modality
        base = f"{code}/{numbers[code]:03d}_{name}"
        look_for_face = options.hide_faces and is_head(s) is not False
        masks = [m for m in s.masks if m.scan is s or not s.is_volume] if s.modality != "RTDOSE" else []
        jobs.append((s, masks, str(work / base), ending, orientation, look_for_face, is_head(s) is True))
        facts.append({"patient": code} | {k: s.get(v) for k, v in FACTS.items()})

    rows, structures, without_face, unclear = [], [], 0, 0
    for done, ((s, *_), known, (files, notes, problem, head)) in enumerate(
        zip(jobs, facts, in_workers(_save_one, jobs, stop, fewest=4)), 1
    ):
        if problem:
            result.held_back.append((s.first.path, problem))
        for path, shape, spacing, axes, kind, marked in files:
            file = Path(path).relative_to(work).as_posix()
            size = " x ".join(str(n) for n in shape)
            rows.append([file, kind, known["patient"], size, " x ".join(f"{v:.3g}" for v in spacing), axes, *list(known.values())[1:]])
            structures += [[file, known["patient"], number, name, f"{ml:.3f}"] for number, name, ml in marked]
            result.saved += 1
        result.held_back += [(s.first.path, note) for note in notes]
        without_face, unclear = without_face + (head == "removed"), unclear + (head == "unclear")
        progress(done, len(jobs))
    result.stopped = stop() and len(rows) < len(jobs)
    header = ["file", "kind", "patient", "size", "voxel size (mm)", "axes", *FACTS]
    write_csv(work / "volumes.csv", header, rows)
    if structures:
        write_csv(work / "structures.csv", ["file", "patient", "value", "structure", "volume (ml)"], structures)
        result.changed.append(f"{plural(len({r[0] for r in structures}), 'segmentation')} saved on the grid of the scan.")
    if without_face:
        result.changed.append(f"The face was removed from {plural(without_face, 'head scan')}. The brain was not touched.")
    if unclear:
        result.changed.append(f"No head was recognised in {plural(unclear, 'volume')}, so nothing was removed there. Look at them.")
    if wanted:
        save_fact_table(wanted, codes, work / "patients.csv")
    if patients:
        result.link_table = save_link_table(options.project, patients)
    finish(work, result)
    return result


def _save_one(job: tuple) -> tuple[list, list[str], str, str]:
    """Runs in a worker process: (saved files, notes, reason why nothing was saved, what was done with the face)."""
    series, masks, base, ending, orientation, look_for_face, sure = job
    files: list = []
    notes: list[str] = []
    try:
        volumes = _from_file(series) if series.is_volume else build(series)
        head = ""
        for volume in volumes:
            voxels = volume.voxels
            alignment = None
            if look_for_face and min(voxels.shape[:3]) >= 10:
                alignment = _find_head(volume)
                if alignment.reliable:
                    head = "" if alignment.brain_only else "removed"
                elif sure:
                    return files, notes, "The face could not be removed reliably.", ""
                else:
                    alignment, head = None, "unclear"
            face = None
            if alignment is not None and not alignment.brain_only:
                face = face_region(voxels.shape[:3], volume.affine, alignment)
                voxels = np.array(voxels)
                voxels[face] = voxels[..., 0].min() if voxels.ndim > 3 else voxels.min()
            files.append(_write(f"{base}{volume.suffix}", ending, orientation, voxels, volume))
            for number, mask in enumerate(masks, 1):
                more = f"_{number}" if len(masks) > 1 else ""
                files += _save_mask(mask, volume, face, f"{base}{volume.suffix}_mask{more}", ending, orientation, notes)
        return files, notes, "", head
    except ValueError as error:
        return files, notes, str(error), ""
    except Exception as error:
        return files, notes, str(error)[:200] or type(error).__name__, ""


def _from_file(series: Series) -> list[Volume]:
    voxels, grid = load_volume(series.first.path)
    if grid.slope != 1 or grid.shift:
        voxels = (voxels * grid.slope + grid.shift).astype(np.float32)
    return [Volume(voxels, grid.affine)]


def _find_head(volume: Volume) -> Alignment:
    voxels = volume.voxels[..., 0] if volume.voxels.ndim > 3 else volume.voxels
    lps = np.diag([-1, -1, 1, 1]) @ volume.affine
    spacing = np.maximum(np.linalg.norm(lps[:3, :3], axis=0), 1e-6)
    return align_head(voxels.transpose(2, 1, 0), lps[:3, 3], spacing, (lps[:3, :3] / spacing).ravel())


def _save_mask(mask: Series, volume: Volume, face: np.ndarray | None, base: str, ending: str, orientation: str, notes: list[str]) -> list:
    names = {s.number: s.name for s in structures_of(mask.first)}
    loaded = load_mask(mask.first.path)
    layers = [v.transpose(2, 1, 0) for v in stack_layers(loaded, [volume.plane(k) for k in range(volume.voxels.shape[2])])]
    if not layers:
        notes.append(f"The segmentation “{mask.name}” marks nothing in this scan.")
        return []
    files = []
    ml = float(abs(np.linalg.det(volume.affine[:3, :3]))) / 1000
    for number, layer in enumerate(layers, 1):
        if face is not None:
            layer[face] = 0  # the outline of the skin shows the face as well
        counts = np.bincount(layer.ravel(order="K"))
        marked = [
            (int(n), safe_description(names.get(int(n), "")) or f"Label {n}", int(counts[n]) * ml) for n in np.flatnonzero(counts) if n
        ]
        own = f"{base}{f'_{number}' if len(layers) > 1 else ''}"
        files.append(_write(own, ending, orientation, layer, volume, marked))
        labels = {"background": 0} | {name if [m[1] for m in marked].count(name) == 1 else f"{name} {n}": n for n, name, _ in marked}
        Path(f"{own}.json").write_text(json.dumps({"labels": labels}, indent=2, ensure_ascii=False), encoding="utf-8")
    return files


def _write(base: str, ending: str, orientation: str, voxels: np.ndarray, volume: Volume, marked: list | None = None) -> tuple:
    """Scan and segmentation are turned at the very end and alike, so they stay on the same grid."""
    voxels, volume = turned(voxels, volume, orientation)
    names = None if marked is None else {n: name for n, name, _ in marked}
    path = write_volume(base, ending, voxels, volume, names)
    kind = "scan" if marked is None else "segmentation"
    return str(path), voxels.shape, volume.zooms[:3], orientation_of(volume.affine), kind, marked or []
