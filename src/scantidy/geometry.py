"""Put slices in the order they lie in the body and find the holes."""

from __future__ import annotations

from collections import Counter
from statistics import median

from scantidy.model import Image, Series


def floats(value: str) -> list[float]:
    try:
        return [float(v) for v in value.split("\\")] if value else []
    except ValueError:
        return []


def normal_of(image: Image) -> tuple[float, float, float] | None:
    return direction(image.get("ImageOrientationPatient"))


def projected(position, normal) -> float:
    return sum(p * n for p, n in zip(position, normal))


def direction(orientation: str) -> tuple[float, float, float] | None:
    """Direction perpendicular to the slice."""
    o = floats(orientation)
    if len(o) != 6:
        return None
    a, b, c, d, e, f = o
    n = (b * f - c * e, c * d - a * f, a * e - b * d)
    length = sum(v * v for v in n) ** 0.5
    return tuple(v / length for v in n) if length > 1e-6 else None


def arrange(series: Series) -> None:
    """Sort by position along the scan axis. File names and slice numbers are only a fallback."""
    images = series.images
    if len(images) == 1 and images[0].offsets:  # one multi-frame file with all slices
        series.offsets = sorted(set(images[0].offsets))
        series.gaps = find_gaps(series.offsets)
        return
    normal = normal_of(images[0])
    by_number = lambda i: (i.number is None, i.number or 0, i.path)  # noqa: E731
    one_direction = len({i.get("ImageOrientationPatient") for i in images}) == 1 or all(
        (n := normal_of(i)) and normal and sum(x * y for x, y in zip(n, normal)) > 0.999 for i in images
    )
    if not normal or not one_direction or any(i.position is None for i in images):
        images.sort(key=by_number)
        return

    offset = {id(i): projected(i.position, normal) for i in images}
    # Rounded to 0.01 mm, so that repeated acquisitions of one slice count as one position.
    counts = Counter(round(v, 2) for v in offset.values())
    series.offsets = sorted(counts)
    if len(counts) == len(images):
        images.sort(key=lambda i: offset[id(i)])
    else:  # several volumes in one series (time points, echoes, b-values): keep the acquisition order
        images.sort(key=by_number)
    series.gaps = find_gaps(series.offsets)


def usual_step(offsets: list[float]) -> float | None:
    """Slice distance, if the series has one. None for scouts and other irregular sets."""
    if len(offsets) < 4:
        return None
    steps = [b - a for a, b in zip(offsets, offsets[1:])]
    step = median(steps)
    regular = sum(abs(s - step) <= 0.05 * step + 0.02 for s in steps)
    return step if step > 0 and regular >= 0.7 * len(steps) else None


def find_gaps(offsets: list[float]) -> list[tuple[float, float]]:
    step = usual_step(offsets)
    return [(a, b) for a, b in zip(offsets, offsets[1:]) if b - a > 1.5 * step] if step else []


def missing_slices(series: Series) -> int:
    step = usual_step(series.offsets)
    return sum(round((b - a) / step) - 1 for a, b in series.gaps) if step else 0
