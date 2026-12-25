"""Sort single images into series."""

from __future__ import annotations

import os

from collections import defaultdict

from scantidy.geometry import arrange
from scantidy.model import Image, Series


def group(images: list[Image]) -> list[Series]:
    """Images with the same series ID form a series; repeated files are set aside as copies."""
    shared: dict[tuple, dict] = {}  # slices of a series have equal tags: keep one dict, not thousands
    members: dict[tuple[str, str], list[Image]] = defaultdict(list)
    for image in images:
        image.tags = shared.setdefault(tuple(image.tags.items()), image.tags)
        # Patient is part of the key: a series ID used for two patients must not mix them.
        members[image.get("SeriesInstanceUID") or os.path.dirname(image.path), image.get("PatientID")].append(image)

    result = []
    for (uid, _), found in members.items():
        found.sort(key=lambda i: i.path)
        seen: dict[str, Image] = {}
        unique, copies = [], []
        for image in found:
            original = seen.get(image.uid) if image.uid else None
            if original and is_copy(original, image):
                copies.append(image)
            else:
                seen.setdefault(image.uid, image)
                unique.append(image)
        series = Series(uid, unique, copies)
        arrange(series)
        result.append(series)
    result.sort(key=lambda s: (s.patient.casefold(), s.get("StudyDate"), series_number(s), s.name.casefold(), s.uid))
    return result


def is_copy(a: Image, b: Image) -> bool:
    """Equal in everything that was read. Files that differ in any of it are kept, and reported."""
    return all(getattr(a, name) == getattr(b, name) for name in ("size", "number", "position", "print_", "damaged", "tags"))


def series_number(series: Series) -> int:
    value = series.get("SeriesNumber")
    return int(value) if value.lstrip("-").isdigit() else 0
