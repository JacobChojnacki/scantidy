"""Divide a dataset into training, validation and test, so that the test result means something.

Models score too well when the test set holds a person or an image they were trained on. Here everything
that belongs together is tied into one group first: the same patient ID, the same name and birth date, the
same study, and images that look the same even after recompression, resizing or another window setting.
Groups are then divided; no group is ever cut.
"""

from __future__ import annotations

import csv
import hashlib
import os
import re

from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import date
from pathlib import Path

from clapeg.learn.card import card, remarks
from clapeg.learn.cases import PARTS, Case, make_cases, tie
from clapeg.learn.labels import doubtful_labels
from clapeg.learn.recognise import Look, find_equal, look
from clapeg.model import Library, Photo, Series, plural
from clapeg.read.pixels import frames_of
from clapeg.save.files import Result, check_target, finish, never, new_folder, nothing
from clapeg.save.tables import write_csv
from clapeg.save.workers import in_workers
from clapeg.scan import Progress


def divide(cases: list[Case], shares: tuple[float, float, float], seed: int = 0, earlier: dict[str, str] | None = None) -> None:
    """Give each group a part. Labels, manufacturers and sexes are spread evenly; the same seed gives the same result.

    `earlier` maps files to the part they had before: they stay there, so a test set stays unseen when data is added.
    """
    groups: dict[int, list[Case]] = defaultdict(list)
    for case in cases:
        groups[case.group].append(case)
    wanted = [p for p, share in zip(PARTS, shares) if share > 0]
    if len(groups) < len(wanted):
        raise ValueError(f"Only {plural(len(groups), 'independent group')} of patients found. At least {len(wanted)} are needed.")
    share = {p: s / sum(shares) for p, s in zip(PARTS, shares) if s > 0}

    def stratum(members: list[Case]) -> tuple[str, str, str]:
        c = members[0]
        return c.label, c.facts.get("manufacturer", "").casefold(), c.facts.get("sex", "")

    def order(members: list[Case]) -> str:
        return hashlib.sha256(f"{seed}:{min(c.key for c in members)}".encode()).hexdigest()

    total: Counter[str] = Counter()
    inside: dict[tuple, Counter[str]] = defaultdict(Counter)

    def put(members: list[Case], part: str) -> None:
        for case in members:
            case.part = part
        total[part] += 1
        inside[stratum(members)][part] += 1

    free = []
    for members in sorted(groups.values(), key=order):
        before = {earlier[p] for c in members for p in c.paths if earlier and p in earlier}
        if len(before) > 1:
            raise ValueError(f"The earlier split has the same person or image in {' and '.join(sorted(before))}: {members[0].paths[0]}")
        put(members, before.pop()) if before else free.append(members)
    for left, members in zip(range(len(free), 0, -1), free):
        here = inside[stratum(members)]
        empty = [p for p in share if not total[p]]

        def lack(part: str, here: Counter = here) -> float:
            """How far a part is behind its share, in this stratum and overall."""
            return share[part] * (here.total() + 1) - here[part] + share[part] * (total.total() + 1) - total[part]

        # In a small dataset the last groups go to parts that would otherwise stay empty.
        put(members, max(empty if empty and left <= len(empty) else share, key=lambda p: (round(lack(p), 9), share[p])))


def save_split(
    library: Library, series: list[Series], photos: list[Photo], parent: str | os.PathLike, shares: tuple[float, float, float] = (70, 15, 15),
    seed: int = 0, keep: str | os.PathLike = "", pictures: bool = False, patients: str | os.PathLike = "", progress: Progress = nothing,
    stop: Callable[[], bool] = never,
) -> Result:  # fmt: skip
    check_target(library, parent, 0)
    earlier = read_table(keep, library.root, "part") if keep else None
    # Scans and photos never belong to one dataset: photos count only if asked for, or if there is nothing else.
    pictures = pictures or not any(s.get("Rows") for s in series)
    given = read_table(patients, library.root, "patient") if patients else {}
    cases = make_cases(library, [] if pictures else series, photos if pictures else [], given)

    jobs = []
    for case in cases:
        if isinstance(case.item, Series):
            frames = frames_of(case.item.images)
            is_mask = case.item.modality == "NIfTI" and re.fullmatch("(?i)seg|mask|labels?", case.item.name)
            jobs.append(("scan", [] if is_mask else [frames[len(frames) * q // 4] for q in (2, 1, 3)]))
        else:
            jobs.append(("photo", [case.item.path]))
    looks: list[Look | None] = []
    for value in in_workers(look, jobs, stop):
        looks.append(value)
        progress(len(looks), 2 * len(jobs))
    if stop():
        raise ValueError("Stopped. Nothing was saved.")
    equal, tied, skipped = find_equal(looks, stop, lambda done, total: progress(len(jobs) + done, 2 * len(jobs)))
    if stop():
        raise ValueError("Stopped. Nothing was saved.")
    altered = len(set(tied) - set(equal))
    tie(cases, [*equal, *tied])
    divide(cases, shares, seed, earlier)
    doubtful = doubtful_labels(looks, [c.label for c in cases], [c.group for c in cases])
    notes = remarks(cases, equal, altered, len(doubtful), skipped)
    progress(1, 1)

    result = Result(new_folder(parent, f"clapeg split {date.today()}"), saved=3, notes=notes)
    result.counts = {p: (len({c.group for c in cases if c.part == p}), sum(c.part == p for c in cases)) for p in PARTS}
    work = result.folder.with_name(result.folder.name + " (incomplete)")
    work.mkdir()
    ordered = sorted(cases, key=lambda c: (PARTS.index(c.part), c.group, c.paths[0]))

    def place(path: str) -> str:
        return Path(path).relative_to(library.root).as_posix()

    write_csv(
        work / "split.csv", ["part", "group", "label", "patient", "series", "images", "problems", "first file"],
        ([c.part, c.group, c.label, c.patient, c.item.name if isinstance(c.item, Series) else "", len(c.paths),
          " ".join(f.text for f in c.item.findings if f.level == "problem"), place(c.paths[0])] for c in ordered),
    )  # fmt: skip
    files = ([c.part, c.group, c.label, n, place(p)] for c in ordered for n, p in enumerate(c.paths, 1))
    write_csv(work / "files.csv", ["part", "group", "label", "position", "file"], files)
    if equal or tied:
        kinds = [(pair, "same image") for pair in sorted(set(equal))]
        kinds += [(pair, "altered version or neighbouring slice") for pair in sorted(set(tied) - set(equal))]
        rows = ([place(cases[a].paths[0]), place(cases[b].paths[0]), cases[a].label, cases[b].label, kind] for (a, b), kind in kinds)
        write_csv(work / "equal images.csv", ["first", "second", "label of first", "label of second", "kind"], rows)
    if doubtful:
        rows = ([place(cases[i].paths[0]), cases[i].label, better, f"{doubt:.2f}"] for i, better, doubt in doubtful)
        write_csv(work / "labels to check.csv", ["file", "label", "looks more like", "doubt"], rows)
    (work / "dataset card.md").write_text(card(library, cases, notes, seed, shares), encoding="utf-8")
    finish(work, result)
    return result


def read_table(path: str | os.PathLike, root: str, column: str) -> dict[str, str]:
    """A CSV file with the columns "file" (relative to the folder) and `column`: file -> value."""
    with open(path, newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        if not {"file", column} <= set(rows.fieldnames or ()):
            raise ValueError(f"This table needs the columns “file” and “{column}”: {path}")
        return {str(Path(root) / row["file"].removeprefix("'")): row[column] for row in rows if row[column]}
