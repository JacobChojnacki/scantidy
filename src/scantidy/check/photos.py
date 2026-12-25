"""What can be wrong with photos."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime

from scantidy.model import NOTE, Finding, Photo


def check_photos(photos: list[Photo]) -> None:
    same = defaultdict(list)
    for photo in photos:
        photo.findings = check_photo(photo)
        if photo.digest:
            same[photo.digest].append(photo)
    for group in same.values():
        # The oldest file with the shortest path counts as the original.
        for photo in sorted(group, key=lambda p: (len(p.path), p.path))[1:]:
            photo.findings.append(Finding("copy", "An exact copy of another photo.", NOTE))


def check_photo(photo: Photo) -> list[Finding]:
    found = []
    if photo.damaged:
        found.append(Finding("damaged", f"{photo.damaged}."))
    if photo.taken:
        when = datetime.fromisoformat(photo.taken)
        reset = when.month == when.day == 1 and when.hour == 0 and when.minute < 10
        if when > datetime.now() or when.year < 1990:
            found.append(Finding("wrong-date", f"The camera date {photo.taken[:10]} cannot be right."))
        elif reset:
            found.append(Finding("wrong-date", "The camera clock was probably not set.", NOTE))
    elif photo.camera:
        found.append(Finding("no-date", "The camera did not store a date.", NOTE))
    if photo.latitude is not None:
        found.append(Finding("location", "Shows where it was taken.", NOTE))
    return found
