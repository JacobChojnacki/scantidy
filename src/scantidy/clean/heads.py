"""Remove the face from head scans: lay the average head over the scan and empty its face region."""

from __future__ import annotations

import warnings

from dataclasses import dataclass
from functools import cache

import numpy as np

from scantidy.clean.writing import MODELS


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
    best_fit, best = 1.0, first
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
    background = values[int(np.argmax(counts))]
    if int(np.max(counts)) < 0.4 * part.size:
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
