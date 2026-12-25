"""Recognise the same image again, and find labels that do not fit the image.

Two ways to compare images, because each has its strength:

- How it looks as a whole (48 x 48 numbers). Very fast. Survives compression, resizing and other window settings.
- Characteristic points (SIFT) that lie in the same arrangement. Survives turning, mirroring and cropping as well.

Tested on 243 BraTS patients: no pair of different people looked the same (0.97 or more), and none of 10,469
candidate pairs of different people shared more than 14 points.
"""

from __future__ import annotations

import warnings

from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from PIL import Image as Pillow

from scantidy.model import Series
from scantidy.read.pixels import frames_of, load_slice
from scantidy.save.workers import in_workers

SAME = 0.97  # an altered copy scores 0.979 or more in 99 % of cases (JPEG 50, 60 % size, window, gamma, noise)

SIDE = 48

POINTS = 120  # points per image

TIED = 20  # this many points in the same arrangement: same image or neighbouring slice, keep together

EQUAL = 40  # this many: surely the same image

FITS, SURE = 0.5, 0.75  # laid over each other, they must also look alike; different chest X-rays reach 0.7, copies 0.79 or more

MOST = 20000  # above this many images the search for points would take too long


@dataclass(slots=True)
class Look:
    whole: np.ndarray
    places: np.ndarray  # points: x, y
    points: np.ndarray  # points: 128 numbers each
    mirrored: tuple[np.ndarray, np.ndarray]
    shape: np.ndarray  # what the label check sees
    small: np.ndarray  # a quarter of the size in which the points were found


def look(job: tuple[str, list]) -> Look | None:
    """Runs in a worker process. `job` is ("scan", [(file, frame), ...]) or ("photo", [file])."""
    from PIL import ImageOps

    kind, places = job
    images = []
    try:
        for place in places:
            if kind == "scan":
                values = load_slice(*place).values
                images.append(values.mean(axis=2) if values.ndim == 3 else values)
            else:
                with warnings.catch_warnings(), Pillow.open(place) as photo:
                    warnings.simplefilter("ignore")
                    photo.draft("L", (640, 640))
                    images.append(np.asarray(ImageOps.exif_transpose(photo).convert("L")))
        if not images:
            return None
        whole = np.concatenate([describe(i) for i in images])
        length = float(np.linalg.norm(whole))
        if length < 0.5:
            return None  # blank images look like nothing
        plain = to_grey(images[0], 320)
        return Look(
            (whole / length).astype(np.float32), *find_points(plain), find_points(plain[:, ::-1]), outline(images[0]), to_grey(plain, 80)
        )
    except Exception:
        return None  # cannot be displayed: it can only be tied by its header


def limits(values: np.ndarray) -> tuple[float, float]:
    step = [max(1, n // 256) for n in values.shape]
    low, high = np.percentile(values[:: step[0], :: step[1]], (0.5, 99.5))
    return float(low), float(high)


def describe(values: np.ndarray) -> np.ndarray:
    """What an image looks like, without brightness, contrast and slow shading."""

    values = values.astype(np.float32)
    low, high = limits(values)
    image = Pillow.fromarray(np.clip(values, low, high)).resize((SIDE, SIDE), Pillow.Resampling.BOX)
    coarse = image.resize((SIDE // 6, SIDE // 6), Pillow.Resampling.BOX).resize((SIDE, SIDE), Pillow.Resampling.BILINEAR)
    detail = np.asarray(image) - np.asarray(coarse)
    detail = detail - detail.mean()
    length = np.linalg.norm(detail)
    return (detail / length if length > 1e-3 * max(1e-6, high - low) else detail * 0).ravel()


def to_grey(values: np.ndarray, side: int) -> np.ndarray:
    import cv2

    low, high = limits(values)
    grey = np.clip((values.astype(np.float32) - low) * (255 / max(high - low, 1e-6)), 0, 255).astype(np.uint8)
    scale = side / max(grey.shape)
    size = max(16, round(grey.shape[1] * scale)), max(16, round(grey.shape[0] * scale))
    return cv2.resize(grey, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


def find_points(grey: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    points, numbers = cv2.SIFT_create(POINTS, contrastThreshold=0.02).detectAndCompute(np.ascontiguousarray(grey), None)  # type: ignore[attr-defined]
    if numbers is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8)
    numbers = np.sqrt(numbers[:POINTS] / np.maximum(numbers[:POINTS].sum(axis=1, keepdims=True), 1e-6))  # RootSIFT
    return np.array([p.pt for p in points[:POINTS]], np.float32), np.minimum(255, numbers * 512).astype(np.uint8)


def find_equal(
    looks: list[Look | None], stop: Callable[[], bool] = lambda: False, progress: Callable[[int, int], None] = lambda done, total: None
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], bool]:
    """(pairs showing the same image, pairs to keep together, whether the point search was left out)."""
    equal: set[tuple[int, int]] = set()
    for size in {len(v.whole) for v in looks if v}:  # three images of a scan, one of a photo
        equal |= set(lookalikes([v.whole if v and len(v.whole) == size else None for v in looks]))
    tied: set[tuple[int, int]] = set()
    known = {i: v for i, v in enumerate(looks) if v is not None}
    usable = [i for i, v in known.items() if len(v.points) >= TIED // 2]
    if len(usable) < 2 or len(usable) > MOST:
        return sorted(equal), [], len(usable) > MOST
    import cv2

    everything = np.concatenate([known[i].points for i in usable]).astype(np.float32)
    owner = np.repeat(np.array(usable), [len(known[i].points) for i in usable])
    index = cv2.flann_Index(everything, {"algorithm": 1, "trees": 4})  # type: ignore[attr-defined]

    def partners(i: int) -> list[tuple[int, int, int]]:
        found: list[tuple[int, int, int]] = []
        if stop():
            return found
        small = known[i].small
        for (places, points), picture in (((known[i].places, known[i].points), small), (known[i].mirrored, small[:, ::-1])):
            if not len(points):
                continue
            nearest, _ = index.knnSearch(points.astype(np.float32), min(6, len(owner)), params={"checks": 64})
            votes = Counter(int(o) for row in nearest for o in set(owner[row]))
            for other, count in votes.most_common(9):
                if other == i or count < 4:
                    continue
                fitting, move = in_arrangement(places, points, known[other].places, known[other].points)
                if fitting >= TIED and move is not None:
                    alike = laid_over(picture, known[other].small, move)
                    if alike >= FITS:
                        found.append((min(i, other), max(i, other), fitting if alike >= SURE else TIED))
        return found

    with ThreadPoolExecutor(4) as pool:
        for done, found in enumerate(pool.map(partners, usable), 1):
            for a, b, count in found:
                tied.add((a, b))
                if count >= EQUAL:
                    equal.add((a, b))
            if done % 20 == 0:
                progress(done, len(looks))
    return sorted(equal), sorted(tied), False


def in_arrangement(places_a, points_a, places_b, points_b) -> tuple[int, np.ndarray | None]:
    """How many points of two images fit on each other after moving, turning and resizing; and that movement."""
    import cv2

    if min(len(points_a), len(points_b)) < 6:
        return 0, None
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(points_a.astype(np.float32), points_b.astype(np.float32), k=2)
    clear = [m[0] for m in matches if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
    if len(clear) < 6:
        return 0, None
    source, target = places_a[[m.queryIdx for m in clear]], places_b[[m.trainIdx for m in clear]]
    move, inside = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC, ransacReprojThreshold=4)
    if move is None or not 0.5 < float(np.hypot(move[0, 0], move[0, 1])) < 2:
        return 0, None
    return int(inside.sum()), move


def laid_over(one: np.ndarray, other: np.ndarray, move: np.ndarray) -> float:
    """How alike two images are where they cover each other (1: the same).

    Points alone can be fooled: two X-rays of different people with the same lettering share many of them.
    """
    import cv2

    move = move.copy()
    move[:, 2] /= 4  # found in images four times as large
    size = other.shape[1], other.shape[0]
    moved = cv2.warpAffine(one.astype(np.float32), move, size)
    inside = cv2.erode(cv2.warpAffine(np.ones_like(one), move, size), np.ones((5, 5), np.uint8)) > 0
    if inside.mean() < 0.2:
        return 0.0
    parts = []
    for image in (moved, other.astype(np.float32)):
        detail = (cv2.GaussianBlur(image, (0, 0), 1) - cv2.GaussianBlur(image, (0, 0), 8))[inside]
        detail = np.clip(detail, *np.percentile(detail, (2, 98)))  # letters and markers must not outweigh the anatomy
        parts.append((detail - detail.mean()) / (detail.std() + 1e-6))
    return float((parts[0] * parts[1]).mean())


def lookalikes(looks: list[np.ndarray | None]) -> list[tuple[int, int]]:
    """Pairs that look the same as a whole. A short random projection finds candidates, the full comparison decides."""
    known = [i for i, v in enumerate(looks) if v is not None]
    if len(known) < 2:
        return []
    full = np.stack([looks[i] for i in known])
    short = full
    if len(known) > 4000:
        short = full @ np.random.default_rng(0).normal(size=(full.shape[1], 128)).astype(np.float32)
        short /= np.linalg.norm(short, axis=1, keepdims=True)
    limit = SAME if short is full else SAME - 0.07
    pairs = []
    for start in range(0, len(known), 1024):
        near = short[start : start + 1024] @ short.T
        rows, columns = np.nonzero(near >= limit)
        for a, b in zip((rows + start).tolist(), columns.tolist()):
            if a < b and (short is full or float(full[a] @ full[b]) >= SAME):
                pairs.append((known[a], known[b]))
    return pairs


def outline(values: np.ndarray) -> np.ndarray:
    """Directions of edges in 8 x 8 fields, and the image in 24 x 24 points."""
    import cv2

    grey = to_grey(values, 64)
    grey = cv2.resize(grey, (64, 64), interpolation=cv2.INTER_AREA)
    down, right = np.gradient(grey.astype(np.float32) / 255)
    strength = np.hypot(right, down)
    kind = ((np.arctan2(down, right) % np.pi) / np.pi * 9).astype(int) % 9
    fields = np.stack(
        [cv2.resize(np.where(kind == k, strength, 0).astype(np.float32), (8, 8), interpolation=cv2.INTER_AREA) for k in range(9)]
    )
    around = cv2.blur((fields**2).sum(axis=0), (3, 3))
    small = cv2.resize(grey, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return np.concatenate([(fields / np.sqrt(around + 1e-4)).ravel(), small.ravel()]).astype(np.float32)


def look_at(cases: Sequence, stop: Callable[[], bool], progress: Callable[[int, int], None]) -> list[Look | None]:
    """The middle of every series, and every photo. Segmentations are not looked at: they go where their scan goes."""
    jobs: list[tuple[str, list]] = []
    for case in cases:
        if isinstance(case.item, Series):
            frames = frames_of(case.item.images)
            jobs.append(("scan", [] if case.item.is_mask else [frames[len(frames) * q // 4] for q in (2, 1, 3)]))
        else:
            jobs.append(("photo", [case.item.path]))
    looks: list[Look | None] = []
    for value in in_workers(look, jobs, stop):
        looks.append(value)
        progress(len(looks), 2 * len(jobs))
    return looks
