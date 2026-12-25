"""Divide a dataset into training, validation and test, so that the test result means something.

Models score too well when the test set holds a person or an image they were trained on. Here everything
that belongs together is tied into one group first: the same patient ID, the same name and birth date, the
same study, and images that look the same even after recompression, resizing or another window setting.
Groups are then divided; no group is ever cut.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from datetime import date
from functools import partial
from pathlib import Path
from typing import Any

from scantidy.decisions import write_skipped
from scantidy.fields import MOST_GROUPS, UNKNOWN, Fact, find_fact
from scantidy.learn.card import card, remark_on_altered, remarks, remarks_on_facts, remarks_on_people, rounds
from scantidy.learn.cases import PARTS, Case, fold, in_turn, kinds_of, make_cases, tie
from scantidy.learn.labels import doubtful_labels
from scantidy.learn.recognise import Look, find_equal, look_at
from scantidy.learn.shortcuts import find_shortcuts
from scantidy.model import Library, Photo, Series, plural
from scantidy.read.links import case_name
from scantidy.read.tables import main_facts
from scantidy.recipe import save_recipe
from scantidy.save.files import Result, check_target, finish, never, new_folder, nothing
from scantidy.save.tables import write_csv
from scantidy.scan import Progress


def divide(cases: list[Case], shares: dict[str, float], seed: int = 0, earlier: dict[str, str] | None = None) -> None:
    """Give each group a part. Labels, kinds of images, manufacturers and sexes are spread evenly, and what
    was asked for from a table; the same seed gives the same.

    `earlier` maps files to the part they had before: they stay there, so a test set stays unseen when data is added.
    """
    groups: dict[int, list[Case]] = defaultdict(list)
    for case in cases:
        groups[case.group].append(case)
    share = {part: size / sum(shares.values()) for part, size in shares.items() if size > 0}
    if len(groups) < len(share):
        raise ValueError(f"Only {plural(len(groups), 'independent group')} of patients found. At least {len(share)} are needed.")
    if earlier and (other := set(earlier.values()) - set(share)):
        raise ValueError(f"The earlier split has other parts: {', '.join(sorted(other))}.")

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
    even: Sequence[str] = (), folds: int = 0, recipe: dict[str, Any] | None = None, progress: Progress = nothing, stop: Callable[[], bool] = never,
) -> Result:  # fmt: skip
    check_target(library, parent, 0)
    if folds and not 2 <= folds <= 20:
        raise ValueError("Between 2 and 20 rounds are possible.")
    sizes = {fold(n): 1.0 for n in range(1, folds + 1)} if folds else dict(zip(PARTS, shares))
    earlier = read_table(keep, library.root, "part") if keep else None
    # Scans and photos never belong to one dataset: photos count only if asked for, or if there is nothing else.
    pictures = pictures or not any(s.get("Rows") for s in series)
    given = read_table(patients, library.root, "patient") if patients else {}
    spread = [fact_to_spread(name, library) for name in even]
    cases, looks, equal, tied, skipped = arrange(
        library, [] if pictures else series, photos if pictures else [], sizes, seed, earlier, given, spread, progress, stop
    )
    altered = len(set(tied) - set(equal))
    # Whatever is to be spread evenly is probably what a model should learn. Without it, the main columns of the tables are looked at.
    told = find_shortcuts(library, series, spread or main_facts(library))
    first = {s.fact: s for s in reversed(told)}  # one for each fact: the strongest
    doubtful = doubtful_labels(looks, [c.label for c in cases], [c.group for c in cases])
    place = partial(place_in, library.root)
    nnunet, about_nnunet = nnunet_rounds(cases, place) if folds else ([], [])
    notes = [
        *([rounds(folds), *about_nnunet] if folds else []),
        *(remarks_on_people(library, cases)),
        *(remarks_on_facts([f.title for f in spread], cases)),
        *remark_on_altered(altered),
    ]
    warnings = [*(s.text() for s in told if first[s.fact] is s), *remarks(cases, equal, len(doubtful), skipped)]
    notes += warnings
    progress(1, 1)

    result = Result(new_folder(parent, f"scantidy split {date.today()}"), saved=4 + bool(nnunet), notes=notes, warnings=warnings)
    result.counts = {p: (len({c.group for c in cases if c.part == p}), sum(c.part == p for c in cases)) for p in sizes}
    work = result.folder.with_name(result.folder.name + " (incomplete)")
    work.mkdir()
    ordered = sorted(cases, key=lambda c: (in_turn(c.part), c.group, c.paths[0]))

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
    if skipped_text := write_skipped(library, [*series, *photos], work):
        notes.append(skipped_text)
        result.saved += 1
    if recipe is not None:
        how = {"folds": folds} if folds else {"shares": list(shares)}
        save_recipe(recipe | {"split": how | {"seed": seed, "even": [f.title for f in spread]}}, work / "recipe.json")
        result.saved += 1
    if nnunet:
        (work / "splits_final.json").write_text(json.dumps(nnunet, indent=4), encoding="utf-8")
    (work / "dataset card.md").write_text(card(library, cases, notes, seed, shares, [f.title for f in spread], folds), encoding="utf-8")
    finish(work, result)
    return result


def arrange(
    library: Library, series: list[Series], photos: list[Photo], sizes: dict[str, float], seed: int, earlier: dict[str, str] | None,
    given: dict[str, str], spread: list[Fact], progress: Progress, stop: Callable[[], bool],
) -> tuple[list[Case], list[Look | None], list[tuple[int, int]], list[tuple[int, int]], bool]:  # fmt: skip
    """Tie together what belongs to one person or shows the same image, and give every group a part."""
    cases = make_cases(library, series, photos, given)
    for case in cases:
        case.about = tuple((fact.about(case.patient) or (UNKNOWN,))[0] for fact in spread)
    looks = look_at(cases, stop, progress)
    if stop():
        raise ValueError("Stopped. Nothing was saved.")
    equal, tied, skipped = find_equal(looks, stop, lambda done, total: progress(len(cases) + done, 2 * len(cases)))
    if stop():
        raise ValueError("Stopped. Nothing was saved.")
    tie(cases, [*equal, *tied])
    divide(cases, sizes, seed, earlier)
    return cases, looks, equal, tied, skipped


def place_in(root: str, path: str) -> str:
    return Path(path).relative_to(root).as_posix()


def nnunet_rounds(cases: list[Case], place: Callable[[str], str]) -> tuple[list[dict[str, list[str]]], list[str]]:
    """What nnU-Net reads as splits_final.json, and what to say about it.

    nnU-Net calls a case like its segmentation: labelsTr/hip_001.nii.gz is hip_001, BraTS2021_00100_seg.nii.gz is BraTS2021_00100.
    """
    where: dict[str, set[tuple[str, int]]] = defaultdict(set)
    for case in cases:
        if isinstance(case.item, Series) and case.item.is_volume and case.item.is_mask:
            where[case_name(place(case.paths[0]), as_written=True)].add((case.part, case.group))
    if not where:
        return [], []  # nothing that nnU-Net could learn from
    if any(len(found) > 1 for found in where.values()):
        return [], ["No file for nnU-Net was written: segmentations of different patients have the same file name."]
    part_of = {name: next(iter(found))[0] for name, found in where.items()}
    folds = sorted({c.part for c in cases}, key=in_turn)
    made = [
        {"train": sorted(n for n, p in part_of.items() if p != f), "val": sorted(n for n, p in part_of.items() if p == f)} for f in folds
    ]
    return made, [
        f"“splits_final.json” holds the same rounds for nnU-Net, with the {plural(len(part_of), 'case')} that have a segmentation."
    ]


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
    order = sorted(people, key=lambda k: (in_turn(k[0]), k[2], k[1]))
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
