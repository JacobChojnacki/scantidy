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

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

from scantidy.fields import MOST_GROUPS, UNKNOWN, Fact, find_fact
from scantidy.learn.card import card, remarks, remarks_on_facts, remarks_on_people
from scantidy.learn.cases import PARTS, Case, kinds_of, make_cases, tie
from scantidy.learn.labels import doubtful_labels
from scantidy.learn.recognise import Look, find_equal, look
from scantidy.model import Library, Photo, Series, plural
from scantidy.read.pixels import frames_of
from scantidy.save.files import Result, check_target, finish, never, new_folder, nothing
from scantidy.save.tables import write_csv
from scantidy.save.workers import in_workers
from scantidy.scan import Progress


def divide(cases: list[Case], shares: tuple[float, float, float], seed: int = 0, earlier: dict[str, str] | None = None) -> None:
    """Give each group a part. Labels, kinds of images, manufacturers and sexes are spread evenly, and what
    was asked for from a table; the same seed gives the same.

    `earlier` maps files to the part they had before: they stay there, so a test set stays unseen when data is added.
    """
    groups: dict[int, list[Case]] = defaultdict(list)
    for case in cases:
        groups[case.group].append(case)
    wanted = [p for p, share in zip(PARTS, shares) if share > 0]
    if len(groups) < len(wanted):
        raise ValueError(f"Only {plural(len(groups), 'independent group')} of patients found. At least {len(wanted)} are needed.")
    share = {p: s / sum(shares) for p, s in zip(PARTS, shares) if s > 0}

    def stratum(members: list[Case]) -> tuple[str, ...]:
        firsts = (next(filter(None, (c.facts.get(name, "") for c in members)), "") for name in ("manufacturer", "sex"))
        has_mask = str(any(c.kind == "Segmentation" for c in members))
        return next(filter(None, (c.label for c in members)), ""), kinds_of(members), has_mask, *firsts

    def order(members: list[Case]) -> str:
        return hashlib.sha256(f"{seed}:{min(c.key for c in members)}".encode()).hexdigest()

    def groups_of(members: list[Case]) -> list[tuple]:
        """What a person counts for: the exact combination, and each fact from a table for itself."""
        return [stratum(members), *((number, said) for number, said in enumerate(members[0].about))]

    total: Counter[str] = Counter()
    inside: dict[tuple, Counter[str]] = defaultdict(Counter)

    def put(members: list[Case], part: str) -> None:
        for case in members:
            case.part = part
        total[part] += 1
        for own in groups_of(members):
            inside[own][part] += 1

    free = []
    for members in sorted(groups.values(), key=order):
        before = {earlier[p] for c in members for p in c.paths if earlier and p in earlier}
        if len(before) > 1:
            raise ValueError(f"The earlier split has the same person or image in {' and '.join(sorted(before))}: {members[0].paths[0]}")
        put(members, before.pop()) if before else free.append(members)
    for left, members in zip(range(len(free), 0, -1), free):
        counts = [total, *(inside[own] for own in groups_of(members))]
        empty = [p for p in share if not total[p]]

        def lack(part: str, counts: list[Counter] = counts) -> float:
            """How far a part is behind its share, overall and in everything this person counts for."""
            return sum(share[part] * (count.total() + 1) - count[part] for count in counts)

        # In a small dataset the last groups go to parts that would otherwise stay empty.
        put(members, max(empty if empty and left <= len(empty) else share, key=lambda p: (round(lack(p), 9), share[p])))


def save_split(
    library: Library, series: list[Series], photos: list[Photo], parent: str | os.PathLike, shares: tuple[float, float, float] = (70, 15, 15),
    seed: int = 0, keep: str | os.PathLike = "", pictures: bool = False, patients: str | os.PathLike = "",
    even: Sequence[str] = (), progress: Progress = nothing, stop: Callable[[], bool] = never,
) -> Result:  # fmt: skip
    check_target(library, parent, 0)
    earlier = read_table(keep, library.root, "part") if keep else None
    # Scans and photos never belong to one dataset: photos count only if asked for, or if there is nothing else.
    pictures = pictures or not any(s.get("Rows") for s in series)
    given = read_table(patients, library.root, "patient") if patients else {}
    cases = make_cases(library, [] if pictures else series, photos if pictures else [], given)
    spread = [fact_to_spread(name, library) for name in even]
    for case in cases:
        case.about = tuple((fact.about(case.patient) or (UNKNOWN,))[0] for fact in spread)

    jobs: list[tuple[str, list]] = []
    for case in cases:
        if isinstance(case.item, Series):
            frames = frames_of(case.item.images)
            is_mask = case.item.is_mask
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
    notes = [
        *(remarks_on_people(library, cases)),
        *(remarks_on_facts([f.title for f in spread], cases)),
        *remarks(cases, equal, altered, len(doubtful), skipped),
    ]
    progress(1, 1)

    result = Result(new_folder(parent, f"scantidy split {date.today()}"), saved=4, notes=notes)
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
    write_csv(work / "patients.csv", *table_of_people(cases, place, [f.title for f in spread]))
    files = ([c.part, c.group, c.label, n, place(p)] for c in ordered for n, p in enumerate(c.paths, 1))
    write_csv(work / "files.csv", ["part", "group", "label", "position", "file"], files)
    if equal or tied:
        kinds = [(pair, "same image") for pair in sorted(set(equal))]
        kinds += [(pair, "very similar, for example a neighbouring slice") for pair in sorted(set(tied) - set(equal))]
        rows = ([place(cases[a].paths[0]), place(cases[b].paths[0]), cases[a].label, cases[b].label, kind] for (a, b), kind in kinds)
        write_csv(work / "equal images.csv", ["first", "second", "label of first", "label of second", "kind"], rows)
    if doubtful:
        rows = ([place(cases[i].paths[0]), cases[i].label, better, f"{doubt:.2f}"] for i, better, doubt in doubtful)
        write_csv(work / "labels to check.csv", ["file", "label", "looks more like", "doubt"], rows)
    (work / "dataset card.md").write_text(card(library, cases, notes, seed, shares, [f.title for f in spread]), encoding="utf-8")
    finish(work, result)
    return result


def fact_to_spread(name: str, library: Library) -> Fact:
    fact = find_fact(name, library)
    can = [f.title for f in library.facts if f.spreads]
    if fact is None:
        raise ValueError(
            f"No table in the folder has “{name}”. {'There is: ' + ', '.join(can) if can else 'No table with patients was found'}."
        )
    if not fact.spreads:
        raise ValueError(f"“{fact.title}” has {len(fact.groups()):,} different values. Only up to {MOST_GROUPS} can be spread evenly.")
    return fact


def table_of_people(cases: list[Case], place: Callable[[str], str], facts: list[str]) -> tuple[list[str], list[list]]:
    """One row per patient and one column per kind of image: what training on several kinds at once starts from."""
    names = Counter(name for name, _ in {(c.item.name, c.patient) for c in cases if isinstance(c.item, Series) and c.item.is_volume})
    often = {name for name, count in names.items() if count > max(1, 0.02 * len({c.patient for c in cases}))}

    def column(case: Case) -> str:
        """Files like flair.nii.gz carry the name of the sequence; other series are sorted by kind."""
        named = isinstance(case.item, Series) and case.item.is_volume and case.item.name in often
        return case.item.name if named else case.kind  # type: ignore[union-attr]

    about = {(case.group, case.patient): case.about for case in cases}
    people: dict[tuple[str, int, str], dict[str, list[str]]] = {}
    for case in cases:
        own = people.setdefault((case.part, case.group, case.patient), defaultdict(list))
        path = place(case.paths[0])
        own[column(case)].append(path if len(case.paths) == 1 else os.path.dirname(path) or ".")
    columns = sorted({name for own in people.values() for name in own})
    order = sorted(people, key=lambda k: (PARTS.index(k[0]), k[2], k[1]))
    return ["part", "group", "patient", *facts, *columns], [
        [
            part,
            group,
            patient,
            *about[group, patient],
            *(" | ".join(dict.fromkeys(people[part, group, patient].get(c, []))) for c in columns),
        ]
        for part, group, patient in order
    ]


def read_table(path: str | os.PathLike, root: str, column: str) -> dict[str, str]:
    """A CSV file with the columns "file" (relative to the folder) and `column`: file -> value."""
    with open(path, newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        if not {"file", column} <= set(rows.fieldnames or ()):
            raise ValueError(f"This table needs the columns “file” and “{column}”: {path}")
        return {str(Path(root) / row["file"].removeprefix("'")): row[column] for row in rows if row[column]}
