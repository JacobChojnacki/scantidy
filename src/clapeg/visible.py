"""What a person could recognise in the picture itself: written text, faces in photos, and faces in head scans.

Everything runs on this computer with the small models in `clapeg/models`.
"""

from __future__ import annotations

import warnings

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

MODELS = Path(__file__).with_name("models")
Box = tuple[int, int, int, int]  # left, top, right, bottom


def eight_bit(values: np.ndarray) -> np.ndarray:
    if values.dtype == np.uint8:
        return values
    values = values.astype(np.float32)
    low, high = float(values.min()), float(values.max())
    return ((values - low) * (255 / max(high - low, 1e-6))).astype(np.uint8)


# ---------------------------------------------------------------- text


@cache
def _text_model():
    import cv2

    return cv2.dnn.readNetFromONNX(str(MODELS / "text.onnx"))


def find_text(values: np.ndarray, sure: float = 0.5) -> list[Box]:
    """Boxes around everything that looks like writing."""
    import cv2

    image = eight_bit(values)
    image = np.repeat(image[..., None], 3, axis=2) if image.ndim == 2 else image[..., :3]
    rows, columns = image.shape[:2]
    scale = min(4, 960 / max(rows, columns))
    height, width = (max(32, round(n * scale / 32) * 32) for n in (rows, columns))
    net = _text_model()
    ready = cv2.resize(image, (width, height), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 127.5 - 1
    net.setInput(np.ascontiguousarray(ready.transpose(2, 0, 1)[None]))
    likely = net.forward()[0, 0]
    mask = (likely > 0.3).astype(np.uint8)
    boxes = []
    for outline in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(outline)
        inside = mask[y : y + h, x : x + w] > 0
        if min(w, h) < 3 or likely[y : y + h, x : x + w][inside].mean() < sure:
            continue
        edge = max(4, 0.6 * min(w, h))  # the model marks the core of a line; letters reach further
        left, top = int((x - edge) * columns / width), int((y - edge) * rows / height)
        right, bottom = int((x + w + edge) * columns / width) + 1, int((y + h + edge) * rows / height) + 1
        boxes.append((max(0, left), max(0, top), min(columns, right), min(rows, bottom)))
    return boxes


def lines_of(values: np.ndarray) -> list[Box]:
    """Only what is surely a line of writing: single letters (R, L) and anatomy do not count."""
    return [
        (left, top, right, low)
        for left, top, right, low in find_text(values, sure=0.7)
        if (right - left) >= 2 * (low - top) and (low - top) < 0.12 * values.shape[0]
    ]


def written_on_all(images: list[np.ndarray]) -> bool:
    """Writing at the same place in every given image. One image alone can fool the model: a tumour is not a word."""
    if not images:
        return False
    first, *rest = (lines_of(i) for i in images)
    if not rest:
        return len(first) >= 2
    return any(all(any(overlap(box, other) > 0.5 for other in boxes) for boxes in rest) for box in first)


# ---------------------------------------------------------------- faces in photos


@cache
def _face_model():
    import cv2

    return cv2.dnn.readNetFromTFLite(str(MODELS / "faces.tflite"))


def find_faces(photo: np.ndarray, sure: float = 0.5) -> list[Box]:
    """Faces in an RGB photo. The photo is also searched in overlapping parts, for small faces."""
    rows, columns = photo.shape[:2]
    found: list[tuple[float, Box]] = []
    for parts in (1, 2, 4):
        side = int(max(rows, columns) / parts * (1 if parts == 1 else 1.3))
        if side < 96:
            break
        for top in _starts(rows, side):
            for left in _starts(columns, side):
                tile = photo[top : top + side, left : left + side]
                for score, box in _faces_in(tile, side, sure):
                    found.append((score, (box[0] + left, box[1] + top, box[2] + left, box[3] + top)))
    boxes: list[Box] = []
    for _, box in sorted(found, reverse=True):
        if all(overlap(box, other) < 0.3 for other in boxes):
            boxes.append(box)
    return boxes


def _starts(length: int, side: int) -> list[int]:
    if length <= side:
        return [0]
    count = int(np.ceil((length - side) / (0.7 * side))) + 1
    return [round(i * (length - side) / (count - 1)) for i in range(count)]


def _faces_in(tile: np.ndarray, side: int, sure: float) -> list[tuple[float, Box]]:
    import cv2

    square = np.zeros((side, side, 3), np.uint8)
    square[: tile.shape[0], : tile.shape[1]] = tile
    ready = cv2.resize(square, (192, 192), interpolation=cv2.INTER_AREA).astype(np.float32) / 127.5 - 1
    net = _face_model()
    net.setInput(np.ascontiguousarray(ready.transpose(2, 0, 1)[None]))
    outputs = {out.size: out.reshape(48 * 48, -1) for out in net.forward(net.getUnconnectedOutLayersNames())}
    places, scores = outputs[max(outputs)], outputs[min(outputs)][:, 0]
    scores = 1 / (1 + np.exp(-np.clip(scores, -50, 50)))
    found = []
    for i in np.nonzero(scores >= sure)[0]:
        x, y = places[i, 0] / 192 + (i % 48 + 0.5) / 48, places[i, 1] / 192 + (i // 48 + 0.5) / 48
        w, h = places[i, 2] / 192 * 1.35, places[i, 3] / 192 * 1.7  # the model marks eyes to mouth; cover hair and chin
        y -= 0.08 * h
        box = (int((x - w / 2) * side), int((y - h / 2) * side), int((x + w / 2) * side), int((y + h / 2) * side))
        found.append((float(scores[i]), (max(0, box[0]), max(0, box[1]), min(tile.shape[1], box[2]), min(tile.shape[0], box[3]))))
    return found


def overlap(a: Box, b: Box) -> float:
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def cover_faces(photo: np.ndarray) -> tuple[np.ndarray, int]:
    photo = photo.copy()
    faces = find_faces(photo)
    for left, top, right, bottom in faces:
        photo[top:bottom, left:right] = 0
    return photo, len(faces)


# ---------------------------------------------------------------- faces in head scans


@dataclass(frozen=True)
class Alignment:
    """Where the average head lies in this scan. Coordinates are DICOM patient coordinates (LPS, mm)."""

    matrix: tuple[float, ...]
    offset: tuple[float, float, float]
    fit: float  # mutual information; the more negative, the better
    brain_only: bool = False

    @property
    def reliable(self) -> bool:
        if self.brain_only:
            return True
        # A head needs little stretching (0.85 to 1.15 in tests). An abdomen fits only if it is squeezed to 0.3 to 0.65.
        stretch = np.linalg.svd(np.array(self.matrix).reshape(3, 3), compute_uv=False)
        return bool(self.fit <= -0.45 and stretch.min() >= 0.75 and stretch.max() <= 1.35)


@cache
def _head():
    return dict(np.load(MODELS / "head.npz"))


@cache
def _face_region() -> np.ndarray:
    head = _head()
    shape = tuple(int(n) for n in head["face_shape"])
    return np.unpackbits(head["face"], count=int(np.prod(shape))).reshape(shape).astype(bool)


def align_head(volume: np.ndarray, origin, spacing, direction) -> Alignment:
    """Lay the average head over a scan (affine, mutual information, so any contrast works).

    `volume` is slices x rows x columns; origin, spacing and direction as in ITK (x, y, z; LPS).
    """
    import SimpleITK as sitk

    volume = np.ascontiguousarray(volume.astype(np.float32))
    if _brain_only(volume, spacing):
        return Alignment((1, 0, 0, 0, 1, 0, 0, 0, 1), (0, 0, 0), 0.0, brain_only=True)
    scan = sitk.GetImageFromArray(volume)
    scan.SetOrigin([float(v) for v in origin])
    scan.SetSpacing([float(v) for v in spacing])
    scan.SetDirection([float(v) for v in direction])
    head = _head()
    mean = sitk.GetImageFromArray(head["mean"].astype(np.float32))
    mean.SetOrigin(head["mean_origin"].tolist())
    mean.SetSpacing(head["mean_spacing"].tolist())
    mean.SetDirection(head["mean_direction"].tolist())

    def improve(fixed, moving, start, bins: int, share: float, steps: int) -> float:
        method = sitk.ImageRegistrationMethod()
        method.SetMetricAsMattesMutualInformation(bins)
        method.SetMetricSamplingStrategy(method.RANDOM)
        method.SetMetricSamplingPercentage(share, seed=1)
        method.SetInterpolator(sitk.sitkLinear)
        method.SetOptimizerAsGradientDescent(1.0, steps, 1e-6, 8)
        method.SetOptimizerScalesFromPhysicalShift()
        method.SetInitialTransform(start, True)
        method.SetNumberOfThreads(1)
        try:
            method.Execute(fixed, moving)
            return method.GetMetricValue()
        except RuntimeError:  # no overlap from this starting point
            return 0.0

    coarse, coarse_mean = _smaller(scan, 4), _smaller(mean, 4)
    first = sitk.CenteredTransformInitializer(
        coarse, coarse_mean, sitk.AffineTransform(3), sitk.CenteredTransformInitializerFilter.GEOMETRY
    )
    best_fit, best = 1.0, None
    for shift in (0, -40, 40):  # a scan can include the neck, or end above the eyes
        for tilt in (0, 0.3, -0.3):
            start = sitk.AffineTransform(first)
            start.Rotate(1, 2, tilt)
            start.Translate((0, 0, shift))
            fit = improve(coarse, coarse_mean, start, 32, 0.25, 60)
            if fit < best_fit:
                best_fit, best = fit, start
    fit = improve(_smaller(scan, 2.5), mean, best, 48, 0.3, 150)
    matrix = np.array(best.GetMatrix()).reshape(3, 3)
    centre = np.array(best.GetCenter())
    offset = np.array(best.GetTranslation()) + centre - matrix @ centre
    return Alignment(tuple(matrix.ravel().tolist()), tuple(offset.tolist()), float(fit))


def _smaller(image, size: float):
    """Smoothed and resampled to `size` mm, with extreme values cut off."""
    import SimpleITK as sitk

    view = sitk.GetArrayViewFromImage(image)
    low, high = (float(v) for v in np.percentile(view[::3, ::3, ::3], (1, 99.5)))
    count = [max(1, round(n * s / size)) for n, s in zip(image.GetSize(), image.GetSpacing())]
    spacing = [n * s / c for n, s, c in zip(image.GetSize(), image.GetSpacing(), count)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        image = sitk.Clamp(image, sitk.sitkFloat32, low, max(high, low + 1e-3))
        image = sitk.SmoothingRecursiveGaussian(image, [size / 2] * 3) if min(image.GetSize()) >= 4 else image
        return sitk.Resample(image, count, sitk.Transform(), sitk.sitkLinear, image.GetOrigin(), spacing, image.GetDirection(), low)


def _brain_only(volume: np.ndarray, spacing) -> bool:
    """The skull was already removed: an exactly even background, and no more tissue than a brain has."""
    part = volume[::2, ::2, ::2]
    values, counts = np.unique(part, return_counts=True)
    background = values[counts.argmax()]
    if counts.max() < 0.4 * part.size:
        return False
    tissue = volume != background
    litres = float(tissue.sum()) * float(np.prod(spacing)) / 1e6
    # A brain lies free in the image. A cropped head reaches the edge, and its face may still be there.
    edges = [tissue[0], tissue[-1], tissue[:, 0], tissue[:, -1], tissue[:, :, 0], tissue[:, :, -1]]
    return litres < 2.2 and max(float(e.mean()) for e in edges) < 0.12  # 243 BraTS patients: at most 1.97 and 0.08


def face_in_slice(alignment: Alignment, origin, right, down, shape: tuple[int, int]) -> np.ndarray:
    """Which pixels of one slice belong to the face region.

    `right` and `down` are the steps in mm (LPS) from one column and one row to the next.
    """
    rows, columns = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    points = (
        np.asarray(origin, np.float32) + columns[..., None] * np.asarray(right, np.float32) + rows[..., None] * np.asarray(down, np.float32)
    )
    points = points @ np.array(alignment.matrix, np.float32).reshape(3, 3).T + np.array(alignment.offset, np.float32)
    head, region = _head(), _face_region()
    axes = head["face_direction"].reshape(3, 3)
    index = np.rint((points - head["face_origin"]) @ np.linalg.inv(axes).T / head["face_spacing"]).astype(int)
    inside = np.all((index >= 0) & (index < np.array(region.shape[::-1])), axis=-1)
    face = np.zeros(shape, bool)
    x, y, z = (index[..., i][inside] for i in range(3))
    face[inside] = region[z, y, x]
    return face
