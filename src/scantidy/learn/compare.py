"""Are the same people or the same images in two folders?

A model tested on images it was trained on looks better than it is. This happens easily when public collections are
put together: BraTS, for example, contains patients of TCGA under other numbers.
"""

from __future__ import annotations

import os

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from scantidy.learn.cases import Case, make_cases, tie
from scantidy.learn.recognise import find_equal, look_at
from scantidy.model import Library, Photo, plural
from scantidy.read.people import link_people
from scantidy.save.files import never, nothing
from scantidy.save.tables import write_csv
from scantidy.scan import Progress, scan, walk

WHY = {"patient": "same patient ID", "person": "same name and birth date", "study": "same study", "series": "same series"}
SAME_IMAGE = "same image"


@dataclass
class Shared:
    """One person, or one image, that is in both folders."""

    first: str  # patient in the first folder; empty if unknown
    second: str
    why: list[str]
    first_file: str
    second_file: str


@dataclass
class Comparison:
    first: str
    second: str
    people: tuple[int, int]
    found: list[Shared] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def headline(self) -> str:
        if not self.found:
            return "Nobody was found in both folders"
        people = sum(bool(s.first and s.second) for s in self.found)
        images = len(self.found) - people  # nobody knows whose they are
        parts = [plural(n, word) for n, word in ((people, "patient"), (images, "image")) if n]
        return f"{' and '.join(parts)} {'is' if len(self.found) == 1 else 'are'} in both folders"

    def save(self, path: str | os.PathLike) -> None:
        header = [
            "patient in the first folder",
            "patient in the second folder",
            "why",
            "file in the first folder",
            "file in the second folder",
        ]
        write_csv(path, header, ([s.first, s.second, ", ".join(s.why), s.first_file, s.second_file] for s in self.found))


def compare(library: Library, other: str | os.PathLike, progress: Progress = nothing, stop: Callable[[], bool] = never) -> Comparison:
    second = scan(other, progress, stop)
    a, b = Path(library.root).resolve(), Path(second.root).resolve()
    if a == b or a in b.parents or b in a.parents:
        raise ValueError("These two folders are the same, or one lies inside the other.")
    both = Library(library.root, series=[*library.series, *second.series], photos=[*library.photos, *second.photos])
    link_people(both, {path: (size, 0) for root in (library.root, second.root) for path, size, _ in walk(root, [])})  # tables of both sides
    whose = {i.path if isinstance(i, Photo) else i.first.path: both.person(i) for i in both.items if i.patient}
    cases = make_cases(library, library.series, library.photos, whose)
    border = len(cases)
    cases += make_cases(second, second.series, second.photos, whose)

    looks = look_at(cases, stop, progress)
    equal, tied, skipped = find_equal(looks, stop, lambda done, total: progress(len(cases) + done, 2 * len(cases)))
    if stop():
        raise ValueError("Stopped. The folders were not compared to the end.")
    across = sorted({pair for pair in (*equal, *tied) if (pair[0] < border) != (pair[1] < border)})
    tie(cases, across)
    counted = tuple(len({both.person(i) for i in side.items} - {""}) for side in (library, second))
    result = Comparison(library.root, second.root, (counted[0], counted[1]), shared(cases, border, across, (library.root, second.root)))
    if both.people_from and any(s.first.casefold() != s.second.casefold() for s in result.found):
        result.notes.append(
            f"Different numbers of one person were joined with the help of {' and '.join(f'“{t}”' for t in both.people_from)}."
        )
    if skipped:
        result.notes.append(
            "There are too many images to search for turned, mirrored and cropped versions. Only plain copies were searched."
        )
    if unknown := [name for side, name in ((library, "first"), (second, "second")) if any(not i.patient for i in side.items)]:
        result.notes.append(
            f"In the {' and the '.join(unknown)} folder, not every image says whose it is. Such patients are found only by equal images."
        )
    return result


def shared(cases: list[Case], border: int, pairs: list[tuple[int, int]], roots: tuple[str, str]) -> list[Shared]:
    """The groups that reach over the border between the folders."""
    images = defaultdict(list)
    for pair in pairs:
        images[cases[pair[0]].group].append(pair)
    groups: dict[int, tuple[list[Case], list[Case]]] = defaultdict(lambda: ([], []))
    for i, case in enumerate(cases):
        groups[case.group][i >= border].append(case)
    found = []
    for number, (left, right) in groups.items():
        if not left or not right:
            continue
        same = {link for c in left for link in c.links} & {link for c in right for link in c.links}
        why = [text for kind, text in WHY.items() if any(link[0] == kind for link in same)]
        names = ["; ".join(sorted({c.item.patient for c in side if c.item.patient})) for side in (left, right)]
        look_at_these = [(left[0], right[0])]
        if images[number]:
            why.append(SAME_IMAGE)
            one_each = {second: first for first, second in reversed(images[number])}  # every image of the second folder once
            pairs_here = [(cases[first], cases[second]) for second, first in sorted(one_each.items())]
            look_at_these = pairs_here[:1] if all(names) else pairs_here
        for these in look_at_these:
            files = [Path(c.paths[0]).relative_to(root).as_posix() for c, root in zip(these, roots)]
            found.append(Shared(names[0], names[1], why, files[0], files[1]))
    return sorted(found, key=lambda s: (s.first, s.second, s.first_file))
