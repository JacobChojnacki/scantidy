"""A folder that nnU-Net can plan and train on right away: imagesTr, labelsTr, dataset.json and five rounds.

This is for training on this computer, not for sharing: volumes keep the names of their files, and faces stay.
"""

from __future__ import annotations

import json
import os
import re
import shutil

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from scantidy import __version__
from scantidy.clean.codes import Coder
from scantidy.clean.volumes import pack
from scantidy.decisions import write_skipped
from scantidy.fields import UNKNOWN
from scantidy.learn.cases import in_turn
from scantidy.learn.divide import CHANCE, EACH, Plan
from scantidy.learn.split import arrange
from scantidy.model import Library, Photo, Series, plural
from scantidy.people import holdings
from scantidy.read.build import Volume, build
from scantidy.read.labels import structures_of
from scantidy.read.links import case_name
from scantidy.read.masks import load_mask, stack_layers
from scantidy.read.nifti import make_nifti
from scantidy.read.volumes import load_volume
from scantidy.save.files import Result, check_target, finish, never, nothing
from scantidy.save.tables import write_csv
from scantidy.save.workers import in_workers
from scantidy.scan import Progress

ROUNDS = 5
USUAL = 0.8  # kinds of images that this share of the patients has are used, unless others are asked for


@dataclass
class Job:
    case: str
    patient: str
    mask: Series
    images: dict[str, Series]  # kind of image -> series; for DICOM only the scan the mask was drawn on
    labels: list[tuple[int, str]] = field(default_factory=list)  # value in the file -> name


def cases_of(library: Library, series: list[Series]) -> list[Job]:
    """Every segmentation with the images that lie on the same grid."""
    has = holdings(library)
    here = {id(s) for s in series}
    coder = Coder.for_project("default")
    jobs, names = [], Counter[str]()
    volumes: dict[str, list[Series]] = defaultdict(list)
    for s in series:
        if s.is_volume and not s.is_mask:
            volumes[s.patient].append(s)
    for mask in series:
        if not mask.is_mask or mask.scan is None or id(mask.scan) not in here:
            continue
        if mask.is_volume:
            near = [s for s in volumes[mask.patient] if s.get("Grid") == mask.get("Grid")] or [mask.scan]
            images = {has.column[id(s)]: s for s in reversed(near)}
            name = case_name(mask.first.path, as_written=True)
        else:
            images = {has.column[id(mask.scan)]: mask.scan}
            name = coder.patient(library.person(mask) or mask.scan.uid)
        name = re.sub(r"[^\w-]+", "_", name).strip("_") or "case"
        names[name] += 1
        jobs.append(Job(f"{name}_{names[name]}" if names[name] > 1 else name, library.person(mask), mask, images))
    return jobs


def usual_images(jobs: list[Job]) -> list[tuple[str, int]]:
    """(kind of image, how many segmentations have it)"""
    counts = Counter(name for job in jobs for name in job.images)
    return sorted(counts.items(), key=lambda c: (-c[1], c[0].casefold()))


def save_nnunet(
    library: Library, series: list[Series], photos: list[Photo], parent: str | os.PathLike, images: Sequence[str] = (),
    plan: Plan = Plan(folds=ROUNDS), progress: Progress = nothing, stop: Callable[[], bool] = never,
) -> Result:  # fmt: skip
    plan = plan if plan.folds or plan.way == EACH else replace(plan, folds=ROUNDS)
    plan.check()
    jobs = cases_of(library, series)
    if not jobs:
        raise ValueError("nnU-Net learns from segmentations, and here is none that lies on its scan.")
    counts = dict(usual_images(jobs))
    used = (
        [c for c in counts if c.casefold() in {i.casefold() for i in images}]
        if images
        else [c for c, n in counts.items() if n >= USUAL * len(jobs)]
    )
    if not used or len(used) < len(images):
        raise ValueError(f"Choose from these images: {', '.join(counts)}.")
    used.sort(key=str.casefold)
    check_target(library, parent, sum(s.size for j in jobs for s in j.images.values()))

    name = re.sub(r"\W+", "_", os.path.basename(library.root)).strip("_") or "scans"
    number = next(n for n in range(100, 1000) if not list(Path(parent).glob(f"Dataset{n}_*")))
    result = Result(Path(parent) / f"Dataset{number}_{name}")
    work = result.folder.with_name(result.folder.name + " (incomplete)")
    (work / "imagesTr").mkdir(parents=True)
    (work / "labelsTr").mkdir()

    complete = [j for j in jobs if all(c in j.images for c in used)]
    for job in jobs:
        if missing := [c for c in used if c not in job.images]:
            result.held_back.append((job.mask.first.path, f"No {', '.join(missing)} on the same grid."))
    done: list[Job] = []
    tasks = [(j, used, str(work)) for j in complete]
    overlaps = 0
    for count, (job, (labels, problem, overlap)) in enumerate(zip(complete, in_workers(_write_case, tasks, stop, fewest=8)), 1):
        progress(count, 2 * len(complete))
        if problem:
            result.held_back.append((job.mask.first.path, problem))
        else:
            job.labels, overlaps = labels, overlaps + overlap
            done.append(job)
    if stop() or not done:
        shutil.rmtree(work)
        raise ValueError("Stopped. Nothing was saved." if stop() else f"Nothing could be used. {result.held_back[0][1]}")

    known = {title.casefold(): title for j in reversed(done) for _, title in j.labels}
    order = sorted(known, key=lambda t: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", t)])
    if len(order) > 255:
        shutil.rmtree(work)
        raise ValueError(
            f"The segmentations have {len(order):,} different names of structures. More than 255 do not fit into one label file."
        )
    new = {title: n for n, title in enumerate(order, 1)}
    changes = [(str(work / "labelsTr" / f"{j.case}.nii.gz"), {v: new[t.casefold()] for v, t in j.labels}) for j in done]
    moved = {v: n for _, m in changes for v, n in m.items() if v != n}
    for count, _ in enumerate(in_workers(_renumber, [c for c in changes if any(v != n for v, n in c[1].items())], never, fewest=50), 1):
        progress(len(complete) + count // 2, 2 * len(complete))

    labels = {"background": 0} | {known[t]: n for t, n in new.items()}
    of_mask = {j.mask.first.path: j for j in done}
    part: dict[str, str] = {}
    about: dict[str, tuple[str, ...]] = {}
    columns: list[str] = []
    chosen = [s for j in done for s in (j.mask, *(j.images[c] for c in used))]
    rounds: list[dict[str, list[str]]] = []
    try:
        made = arrange(
            library, list({id(s): s for s in chosen}.values()), [], plan,
            progress=lambda n, of: progress(len(complete) + len(complete) // 2 + n * len(complete) // (2 * max(1, of)), 2 * len(complete)),
        )  # fmt: skip
        columns = made.columns
        for case in made.cases:
            if case.paths[0] in of_mask:
                part[of_mask[case.paths[0]].case], about[of_mask[case.paths[0]].case] = case.part, case.about
        training = {c: p for c, p in part.items() if p != "test"}
        rounds = [
            {"train": sorted(c for c, p in training.items() if p != f), "val": sorted(c for c, p in training.items() if p == f)}
            for f in sorted(set(training.values()), key=in_turn)
        ]
        (work / "splits_final.json").write_text(json.dumps(rounds, indent=4), encoding="utf-8")
        result.changed.append(f"{len(rounds)} rounds in splits_final.json. No patient is in training and validation of the same round.")
        result.changed += [*made.told.notes[bool(plan.folds) :], *made.told.warnings]
    except ValueError as error:
        if plan.way != CHANCE or plan.hold:
            shutil.rmtree(work)  # what was asked for cannot be done, so nothing else is done in its place
            raise
        result.changed.append(f"No rounds were made. {error}")
    if tested := [c for c, p in part.items() if p == "test"]:
        move_test(work, tested)
        result.changed.append(
            f"{plural(len(tested), 'case')} for the test in imagesTs and labelsTs. nnU-Net does not train on them. Predict them at the very end."
        )
    channels = {str(n): c for n, c in enumerate(used)}
    dataset = {"channel_names": channels, "labels": labels, "numTraining": len(done) - len(tested), "file_ending": ".nii.gz", "name": name}
    dataset["description"] = f"Written by scantidy {__version__}"
    (work / "dataset.json").write_text(json.dumps(dataset, indent=4, ensure_ascii=False), encoding="utf-8")

    header = ["case", "patient", "fold", *columns]
    rows = ([j.case, j.patient, part.get(j.case, ""), *(about.get(j.case) or [UNKNOWN] * len(columns))] for j in done)
    write_csv(work / "cases.csv", header, rows)

    result.saved = len(done) * (len(used) + 1)
    if told := write_skipped(library, series, work):
        result.changed.append(told)
    result.changed.insert(0, f"{plural(len(done), 'case')} with {', '.join(used)}. Labels: {', '.join(known[t] for t in order)}.")
    if overlaps:
        text = "nnU-Net allows one label per voxel, so there the smaller structure counts, for example the organ and not the body"
        result.changed.append(f"In {plural(overlaps, 'case')}, structures overlap. {text}.")
    marked = Counter(t.casefold() for j in done for t in {title for _, title in j.labels})
    if rare := sorted((n, known[t]) for t, n in marked.items() if n < 0.9 * len(done)):
        some = ", ".join(f"{title} in {n:,}" for n, title in rare[:3]) + (f" and {len(rare) - 3} more" if len(rare) > 3 else "")
        result.changed.append(
            f"Not marked in all {len(done):,} cases: {some}. Where it is not marked, nnU-Net learns that it is not there."
        )
    if moved:
        result.changed.append(f"nnU-Net wants labels without gaps: {', '.join(f'{v} is now {n}' for v, n in sorted(moved.items())[:6])}.")
    progress(2 * len(complete), 2 * len(complete))
    finish(work, result)
    return result


def move_test(work: Path, cases: list[str]) -> None:
    """nnU-Net trains on everything in imagesTr, so what must stay unseen has to leave it."""
    for kind in ("images", "labels"):
        (work / f"{kind}Ts").mkdir()
        for case in cases:
            for path in (work / f"{kind}Tr").glob(f"{case}_[0-9][0-9][0-9][0-9].nii.gz" if kind == "images" else f"{case}.nii.gz"):
                path.rename(work / f"{kind}Ts" / path.name)


def _write_case(task: tuple[Job, list[str], str]) -> tuple[list[tuple[int, str]], str, bool]:
    """Runs in a worker process: (labels in the segmentation, reason why the case cannot be used, whether structures overlap)."""
    job, used, folder = task
    images, overlap = Path(folder, "imagesTr"), False
    try:
        names = {s.number: s.name for s in structures_of(job.mask.first)}
        if job.mask.is_volume:
            voxels, grid = load_volume(job.mask.first.path)
            values = np.asarray(voxels)
            label = np.rint(values).astype(np.int32)
            if values.ndim != 3 or np.min(label) < 0 or np.max(label) > 255:
                return [], "The segmentation is not one volume with labels from 0 to 255.", False
            affine, zooms = grid.affine, Volume(voxels, grid.affine).zooms
            for n, kind in enumerate(used):
                _copy_image(job.images[kind].first.path, images / f"{job.case}_{n:04d}.nii.gz")
        else:
            scan = next(iter(job.images.values()))
            built = build(scan)
            if len(built) != 1 or built[0].voxels.ndim != 3:
                return [], "The scan is more than one volume.", False
            volume = built[0]
            planes = [volume.plane(k) for k in range(volume.voxels.shape[2])]
            layers = [v.transpose(2, 1, 0) for v in stack_layers(load_mask(job.mask.first.path), planes)]
            if not layers:
                return [], "The segmentation is empty.", False
            label, overlap = _one_layer(layers), len(layers) > 1
            affine, zooms = volume.affine, volume.zooms
            (images / f"{job.case}_0000.nii.gz").write_bytes(pack(make_nifti(volume.voxels, affine, zooms), 5))
        there = [int(v) for v in np.unique(label) if v]
        if there and there[-1] > 255:
            raise ValueError("The segmentation has more than 255 structures.")
        target = Path(folder, "labelsTr", f"{job.case}.nii.gz")
        target.write_bytes(pack(make_nifti(label.astype(np.uint8), affine, zooms), 2))
        return [(v, " ".join(names.get(v, "").split()) or f"label {v}") for v in there], "", overlap
    except Exception as error:
        for path in images.glob(f"{job.case}_[0-9][0-9][0-9][0-9].nii.gz"):
            path.unlink()
        return [], str(error)[:200] or type(error).__name__, False


def _one_layer(layers: list[np.ndarray]) -> np.ndarray:
    """Overlapping structures in one volume: the largest is painted first, so that the smaller ones stay visible."""
    sizes = [(int(n), int(v), layer) for layer in layers for v, n in enumerate(np.bincount(layer.ravel(order="K"))) if v and n]
    label = np.zeros(layers[0].shape, np.int32)
    for _, value, layer in sorted(sizes, key=lambda s: (-s[0], s[1])):
        label[layer == value] = value
    return label


def _copy_image(source: str, target: Path) -> None:
    if source.lower().endswith(".nii.gz"):
        shutil.copyfile(source, target)
        return
    voxels, grid = load_volume(source)
    if grid.slope != 1 or grid.shift:
        voxels = (voxels * grid.slope + grid.shift).astype(np.float32)
    target.write_bytes(pack(make_nifti(voxels, grid.affine, Volume(voxels, grid.affine).zooms), 5))


def _renumber(task: tuple[str, dict[int, int]]) -> None:
    path, new = task
    voxels, grid = load_volume(path)
    table = np.arange(256, dtype=np.uint8)
    for before, after in new.items():
        table[before] = after
    voxels = table[np.asarray(voxels).astype(np.uint8)]
    Path(path).write_bytes(pack(make_nifti(voxels, grid.affine, Volume(voxels, grid.affine).zooms), 2))
