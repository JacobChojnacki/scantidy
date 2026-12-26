"""Divide a dataset into training, validation and test, so that the test result means something.

Models score too well when the test set holds a person or an image they were trained on. Here everything
that belongs together is tied into one group first: the same patient ID, the same name and birth date, the
same study, and images that look the same even after recompression, resizing or another window setting.
Groups are then divided; no group is ever cut.
"""

from __future__ import annotations

import csv
import json
import os

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date
from functools import partial
from pathlib import Path
from typing import Any

from scantidy.decisions import write_skipped
from scantidy.fields import UNKNOWN, Fact, Field
from scantidy.learn.card import card, remark_on_altered, remarks, remarks_on_facts, remarks_on_people, rounds
from scantidy.learn.cases import PARTS, Case, in_turn, make_cases, parts_of, tie
from scantidy.learn.divide import CHANCE, EACH, GROUPS, Plan, Told, give_parts, remark_on_groups, remark_on_missing
from scantidy.learn.labels import doubtful_labels
from scantidy.learn.recognise import Look, find_equal, look_at
from scantidy.learn.shortcuts import find_shortcuts
from scantidy.learn.traits import find_trait, in_bands, values_of
from scantidy.model import Library, Photo, Series, plural
from scantidy.read.links import case_name
from scantidy.read.tables import main_facts
from scantidy.recipe import save_recipe
from scantidy.save.files import Result, check_target, finish, never, new_folder, nothing
from scantidy.save.tables import write_csv
from scantidy.scan import Progress


def save_split(
    library: Library, series: list[Series], photos: list[Photo], parent: str | os.PathLike, plan: Plan = Plan(),
    keep: str | os.PathLike = "", pictures: bool = False, patients: str | os.PathLike = "",
    recipe: dict[str, Any] | None = None, progress: Progress = nothing, stop: Callable[[], bool] = never,
) -> Result:  # fmt: skip
    check_target(library, parent, 0)
    plan.check()
    earlier = read_table(keep, library.root, "part") if keep else None
    given = read_table(patients, library.root, "patient") if patients else {}
    series, photos = which(series, photos, pictures)
    made = arrange(library, series, photos, plan, earlier, given, progress, stop)
    cases, equal, tied = made.cases, made.equal, made.tied
    altered = len(set(tied) - set(equal))
    # Whatever is to be spread evenly is probably what a model should learn. Without it, the main columns of the tables are looked at.
    told = find_shortcuts(library, series, [f for f in made.even if isinstance(f, Fact) and f.source] or main_facts(library))
    first = {s.fact: s for s in reversed(told)}  # one for each fact: the strongest
    doubtful = doubtful_labels(made.looks, [c.label for c in cases], [c.group for c in cases])
    place = partial(place_in, library.root)
    nnunet, about_nnunet = nnunet_rounds(cases, place) if plan.folds or plan.way == EACH else ([], [])
    notes = [*made.told.notes, *about_nnunet, *remarks_on_people(library, cases), *remark_on_altered(altered)]
    warnings = [
        *made.told.warnings,
        *(s.text() for s in told if first[s.fact] is s),
        *remarks(cases, equal, len(doubtful), made.skipped),
    ]
    notes += warnings
    progress(1, 1)

    result = Result(new_folder(parent, f"scantidy split {date.today()}"), saved=4 + bool(nnunet), notes=notes, warnings=warnings)
    result.counts, result.names = counted(cases), made.told.names
    work = result.folder.with_name(result.folder.name + " (incomplete)")
    work.mkdir()
    ordered = sorted(cases, key=lambda c: (in_turn(c.part), c.group, c.paths[0]))

    write_csv(
        work / "split.csv", ["part", "group", "label", "patient", "series", "images", "problems", "first file"],
        ([c.part, c.group, c.label, c.patient, c.item.name if isinstance(c.item, Series) else "", len(c.paths),
          " ".join(f.text for f in c.item.findings if f.level == "problem"), place(c.paths[0])] for c in ordered),
    )  # fmt: skip
    write_csv(work / "patients.csv", *table_of_people(cases, place, made.columns))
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
        named = replace(plan, even=tuple(f.title for f in made.even), by=made.by.title if made.by else "")
        save_recipe(recipe | {"split": named.as_recipe()}, work / "recipe.json")
        result.saved += 1
    if nnunet:
        (work / "splits_final.json").write_text(json.dumps(nnunet, indent=4), encoding="utf-8")
    (work / "dataset card.md").write_text(
        card(library, cases, notes, plan.seed, how(plan, made), [f.title for f in made.even]), encoding="utf-8"
    )
    finish(work, result)
    return result


@dataclass
class Arranged:
    """Every case with its part, and all there is to say about it."""

    cases: list[Case]
    told: Told
    by: Field | None
    even: list[Field]
    looks: list[Look | None] = field(default_factory=list)
    equal: list[tuple[int, int]] = field(default_factory=list)
    tied: list[tuple[int, int]] = field(default_factory=list)
    skipped: bool = False  # too many images to search for turned and cropped copies

    @property
    def columns(self) -> list[str]:
        return [f.title for f in things(self.by, self.even)]


def which(series: list[Series], photos: list[Photo], pictures: bool = False) -> tuple[list[Series], list[Photo]]:
    """Scans and photos never belong to one dataset: photos count only if asked for, or if there is nothing else."""
    return ([], photos) if pictures or not any(s.get("Rows") for s in series) else (series, [])


def things(by: Field | None, even: list[Field]) -> list[Field]:
    return [*([by] if by and by.title not in {f.title for f in even} else []), *even]


def arrange(
    library: Library, series: list[Series], photos: list[Photo], plan: Plan, earlier: dict[str, str] | None = None,
    given: dict[str, str] | None = None, progress: Progress = nothing, stop: Callable[[], bool] = never, look: bool = True,
) -> Arranged:  # fmt: skip
    """Tie together what belongs to one person or shows the same image, and give every group a part.

    Without `look` only the headers count. That takes no time, and shows beforehand about how many there will be.
    """
    find = partial(find_trait, library=library, series=series, photos=photos, stop=stop)
    by = find(plan.by) if plan.by and plan.way != CHANCE else None
    even = [find(name) for name in dict.fromkeys(plan.even)]
    cases = make_cases(library, series, photos, given or {})
    made = Arranged(cases, Told(), by, even)
    if look:
        made.looks = look_at(cases, stop, progress)
        if not stop():
            seen = find_equal(made.looks, stop, lambda done, total: progress(len(cases) + done, 2 * len(cases)))
            made.equal, made.tied, made.skipped = seen
    if stop():
        raise ValueError("Stopped. Nothing was saved.")
    tie(cases, [*made.equal, *made.tied])
    describe(cases, by, even)
    made.told = give_parts(cases, plan, by, library, earlier)
    titles = [f.title for f in even]
    folds = sum(p.startswith("fold") for p in counted(cases))
    general = [rounds(folds, "test" in counted(cases))] if plan.folds else []
    made.told.notes = [
        *general,
        *made.told.notes,
        *(remark_on_groups(by, cases) if by and plan.way != EACH else []),
        *remarks_on_facts(titles, cases),
    ]
    made.told.warnings = [*made.told.warnings, *(remark_on_missing(titles, cases) if by else [])]
    return made


def describe(cases: list[Case], by: Field | None, even: list[Field]) -> None:
    """What is known about each patient, once as it is stored and once in a few groups that can be spread evenly."""
    people: dict[tuple[int, str], list[Case]] = defaultdict(list)
    for case in cases:
        people[case.group, case.patient].append(case)
    columns = things(by, even)
    about = {who: {f.title: (values_of(f, members) or [UNKNOWN])[0] for f in columns} for who, members in people.items()}
    bands = {f.title: in_bands(f, [said[f.title] for said in about.values()]) for f in even}
    for who, members in people.items():
        said = tuple(about[who].values())
        spread = tuple(shown(about[who][title]) for title, shown in bands.items())
        for case in members:
            case.about, case.spread = said, spread


def counted(cases: list[Case]) -> dict[str, tuple[int, int]]:
    """Part -> groups of patients, scans"""
    return {p: (len({c.group for c in cases if c.part == p}), sum(c.part == p for c in cases)) for p in parts_of(cases)}


def how(plan: Plan, made: Arranged) -> str:
    """For the dataset card."""
    if plan.way in (CHANCE, GROUPS) and not plan.folds:
        sizes = [plan.sizes.get(p, 0) for p in PARTS]
        return " ".join([f"Shares {' / '.join(f'{100 * s / sum(sizes):.0f}' for s in sizes)}.", *made.told.notes[: plan.way == GROUPS]])
    return made.told.notes[0] if plan.way == CHANCE else " ".join(made.told.notes[: 1 + bool(plan.folds)])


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
    folds = sorted({c.part for c in cases} - {"test"}, key=in_turn)  # a test that is kept apart is in no round
    made = [
        {"train": sorted(n for n, p in part_of.items() if p not in (f, "test")), "val": sorted(n for n, p in part_of.items() if p == f)}
        for f in folds
    ]
    return made, [
        f"“splits_final.json” holds the same rounds for nnU-Net, with the {plural(len(part_of), 'case')} that have a segmentation."
    ]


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
