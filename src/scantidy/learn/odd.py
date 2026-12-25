"""Images that do not fit their name: T1 and T2 swapped, a head cut off, turned or damaged.

Measured on 243 brain tumour patients with four sequences each (TCGA in BraTS 2021):

- Two sequences of a patient swapped on purpose: 146 of 150 images found with the right name, 0 to 2 false alarms more. The
  check looks at both images together; judging each one alone found only 60 % and gave 17 false alarms.
- Images cut off by a third, turned, or with a blank middle: 67 to 100 % found. Noise is not noticed.
- Left as they are, two patients were reported, both rightly so by all signs. In one, vessels are bright in “t1” and not in “t1ce”.
  In the other, the images show 63 mm of the brain, where 21 others show 128 to 146 mm.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from itertools import combinations

import numpy as np

from scantidy.learn.recognise import look_at
from scantidy.model import NOTE, Finding, Library, Series
from scantidy.people import holdings
from scantidy.save.files import never, nothing

SWAPPED = 0.3  # how much better the two names must fit the other way round; every image scores from 0 to 1
FEWEST = 20  # patients with the same kind of image, to know what is usual
FAR = 6  # this many usual deviations away from the others
MOST = 6000  # images compared with each other


class _Seen:
    """`look_at` asks for cases."""

    def __init__(self, item: Series) -> None:
        self.item = item


def can_look(library: Library) -> bool:
    """Only with many patients is it clear what is usual."""
    return library.patient_count >= FEWEST and any(s.get("Rows") and not s.is_mask and s.modality != "Slide" for s in library.series)


def look_closer(
    library: Library, progress: Callable[[int, int], None] = nothing, stop: Callable[[], bool] = never
) -> list[tuple[Series, Finding]]:
    """Everything that only the voxels show: images that do not fit their name, and segmentations that do not fit their image."""
    from scantidy.learn.marks import check_marks

    found = check_images(library, lambda done, total: progress(done, 2 * total), stop) if can_look(library) else []
    return found + (check_marks(library, lambda done, total: progress(total + done, 2 * total), stop) if not stop() else [])


def can_look_closer(library: Library) -> bool:
    return can_look(library) or any(s.is_mask and s.is_volume and s.scan for s in library.series)


def check_images(
    library: Library, progress: Callable[[int, int], None] = nothing, stop: Callable[[], bool] = never
) -> list[tuple[Series, Finding]]:
    """What only shows in the images themselves. Takes about a second for 100 scans, so it runs only when asked for."""
    has = holdings(library)
    kinds: dict[str, list[Series]] = defaultdict(list)
    for s in library.series:
        if s.get("Rows") and not s.is_mask and s.modality != "Slide" and library.person(s):
            kinds[has.column[id(s)]].append(s)
    series = [s for members in kinds.values() if len({library.person(s) for s in members}) >= FEWEST for s in members][:MOST]
    looks = look_at([_Seen(s) for s in series], stop, lambda done, total: progress(done, len(series)))
    if stop():
        return []
    usable = [(s, v.whole) for s, v in zip(series, looks) if v is not None and len(v.whole) == 3 * 48 * 48]
    if len(usable) < FEWEST:
        return []
    items = [s for s, _ in usable]
    images = np.stack([w for _, w in usable]).astype(np.float64)
    names = [has.column[id(s)] for s in items]
    people = [library.person(s).casefold() for s in items]
    found = find_swapped(images, names, people)
    result = [
        (
            items[i],
            Finding("swapped", f"This {names[i]} looks like a {names[j]}, and the {names[j]} of this patient like a {names[i]}.", NOTE),
        )
        for i, j in found
    ]
    swapped = {i for i, _ in found}
    for i, name in find_unlike(images, names):
        if i not in swapped:
            text = f"Looks different from the other {name} images. It may be cut off, turned or damaged."
            result.append((items[i], Finding("unlike", text, NOTE)))
    return result


def find_swapped(images: np.ndarray, names: list[str], people: list[str]) -> list[tuple[int, int]]:
    """(image, the image of the same person it should change names with). A small model learns the names from other people."""
    kinds = sorted(set(names))
    own: dict[str, list[int]] = defaultdict(list)
    for i, person in enumerate(people):
        own[person].append(i)
    if len(kinds) < 2 or sum(len(v) > 1 for v in own.values()) < FEWEST:
        return []
    given = np.array([kinds.index(n) for n in names])
    wanted = np.eye(len(kinds))[given]
    share = wanted.mean(axis=0)
    centred = images - images.mean(axis=0)
    square = np.einsum("ij,ij->i", centred, centred)
    apart = np.maximum(0, square[:, None] + square[None] - 2 * centred @ centred.T)
    alike = np.exp(-2 / np.median(apart[:800, :800]) * apart)
    score = np.zeros_like(wanted)
    order = {person: n for n, person in enumerate(own)}
    where = np.array([order[p] for p in people])
    for turn in range(3):
        part = (np.random.default_rng(turn).permutation(len(own)) % 5)[where]
        for p in range(5):
            train, judged = np.nonzero(part != p)[0], np.nonzero(part == p)[0]
            if not len(judged):
                continue
            weights = np.linalg.solve(alike[np.ix_(train, train)] + 0.3 * np.eye(len(train)), wanted[train] - share)
            score[judged] += (share + alike[np.ix_(judged, train)] @ weights) / 3
    found = []
    for members in own.values():
        gains = {
            (i, j): score[i, given[j]] + score[j, given[i]] - score[i, given[i]] - score[j, given[j]]
            for i, j in combinations(members, 2)
            if given[i] != given[j]
        }
        if gains and max(gains.values()) > SWAPPED:
            i, j = max(gains, key=lambda pair: gains[pair])
            found += [(i, j), (j, i)]
    return found


def find_unlike(images: np.ndarray, names: list[str]) -> list[tuple[int, str]]:
    """Images that are far less like the five most similar ones of their kind than usual."""
    images = images - images.mean(axis=1, keepdims=True)
    images /= np.maximum(np.linalg.norm(images, axis=1, keepdims=True), 1e-9)
    found = []
    for name in sorted(set(names)):
        own = np.array([i for i, n in enumerate(names) if n == name])
        if len(own) < FEWEST:
            continue
        alike = images[own] @ images[own].T
        np.fill_diagonal(alike, -1)
        best = np.sort(alike, axis=1)[:, -5:].mean(axis=1)
        usual = float(np.median(best))
        spread = 1.4826 * float(np.median(np.abs(best - usual)))
        found += [(int(own[k]), name) for k in np.nonzero(best < usual - FAR * max(spread, 0.01))[0]]
    return found
