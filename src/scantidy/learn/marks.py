"""Segmentations that do not lie on what they should mark. Only the voxels can show it, so it runs only when asked for.

Measured on 167 segmentations of brain tumours (TCGA in BraTS 2021), in which mistakes were made on purpose:

- Marked in the black background: none of the untouched ones; 89 to 125 of 167 that were moved by 5 to 20 voxels, 119 to 123 of
  those that were turned.
- Marked on the wrong side: none of the untouched ones, 163 of 167 mirrored ones. In nearly everybody, a tumour is brighter than the
  same place on the other side; a mirrored segmentation is not. Of segmentations of another patient, 36 were noticed this way.
- Tried and left out: single voxels far from the rest (136 of 167 good segmentations have them) and unusually large or small
  tumours (tumours do differ: 13 to 362 ml).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from scantidy.model import NOTE, Finding, Library, Series
from scantidy.read.volumes import load_volume
from scantidy.save.files import never, nothing
from scantidy.save.workers import in_workers

OUTSIDE = 0.005  # this share of what is marked may lie in the background
BACKGROUND = 0.2  # this share of all voxels must have the lowest value, or there is no clear background
FEWEST = 20  # patients, to know what is usual
AGREE = 0.95  # of all patients differ in the same direction
AGAINST = 0.1  # how far to the other side, compared with what is usual


@dataclass(slots=True)
class Place:
    """One segmentation and one image on the same grid."""

    outside: float | None  # share of what is marked that lies in the background
    apart: float | None  # how much brighter the marked place is than its mirror image


def check_marks(
    library: Library, progress: Callable[[int, int], None] = nothing, stop: Callable[[], bool] = never
) -> list[tuple[Series, Finding]]:
    from scantidy.save.nnunet import cases_of

    jobs = [(j.mask, kind, s) for j in cases_of(library, library.series) if j.mask.is_volume for kind, s in j.images.items()]
    tasks = [(mask.first.path, s.first.path) for mask, _, s in jobs]
    seen: dict[int, dict[str, Place]] = defaultdict(dict)
    masks: dict[int, Series] = {}
    for done, ((mask, kind, _), place) in enumerate(zip(jobs, in_workers(_compare, tasks, stop, fewest=8)), 1):
        progress(done, len(jobs))
        if place:
            seen[id(mask)][kind], masks[id(mask)] = place, mask
    if stop():
        return []
    found = []
    for key, places in seen.items():
        shares = [p.outside for p in places.values() if p.outside is not None]
        if shares and min(shares) > OUTSIDE:
            text = f"{100 * min(shares):.0f} % of what is marked lies in the background, where there is nothing."
            found.append(
                (masks[key], Finding("mark-outside", text.replace("0 % of", "A part of", 1) if min(shares) < 0.01 else text, NOTE))
            )
    for key in find_mirrored({k: {kind: p.apart for kind, p in v.items() if p.apart is not None} for k, v in seen.items()}):
        text = "What is marked fits better on the other side. Left and right may be swapped."
        found.append((masks[key], Finding("mirrored", text, NOTE)))
    return found


def find_mirrored(apart: dict[int, dict[str, float]]) -> list[int]:
    """In some kinds of images, the marked place is brighter (or darker) than its mirror image in nearly everybody. Who is the
    exception in all of these kinds?"""
    usual: dict[str, float] = {}
    for kind in sorted({k for v in apart.values() for k in v}):
        values = np.array([v[kind] for v in apart.values() if kind in v])
        middle = float(np.median(values))
        if len(values) >= FEWEST and middle and np.mean(np.sign(values) == np.sign(middle)) >= AGREE:
            usual[kind] = middle
    found = []
    for key, values_here in apart.items():
        told = [values_here[k] / u for k, u in usual.items() if k in values_here]
        if told and max(told) < -AGAINST:
            found.append(key)
    return found


def _compare(task: tuple[str, str]) -> Place | None:
    """Runs in a worker process."""
    try:
        voxels, grid = load_volume(task[1])
        return compare(np.asarray(voxels), np.asarray(load_volume(task[0])[0]) != 0, grid.affine)
    except Exception:
        return None  # what cannot be read was reported when the folder was opened


def compare(voxels: np.ndarray, marked: np.ndarray, affine: np.ndarray) -> Place | None:
    if voxels.shape != marked.shape or voxels.ndim != 3 or not marked.any():
        return None
    body = voxels > voxels.min()
    if body.mean() > 1 - BACKGROUND or not body.any():
        return Place(None, None)
    across = int(np.argmax(np.abs(affine[0, :3])))  # the axis from left to right
    there = np.nonzero(body.any(axis=tuple(a for a in range(3) if a != across)))[0]
    turned = np.flip(marked, across)  # around the middle of the body, not of the image
    turned = np.roll(turned, int(there[0] + there[-1]) - (marked.shape[across] - 1), across) & body
    inside = voxels[body].astype(np.float32)
    middle = np.median(inside)
    spread = 1.4826 * float(np.median(np.abs(inside - middle))) or 1.0
    apart = float((voxels[marked & body].mean() - voxels[turned].mean()) / spread) if turned.any() and (marked & body).any() else None
    return Place(float(1 - body[marked].mean()), apart)
