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
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from clapeg import __version__
from clapeg.export import Progress, Result, check_target, finish, in_workers, never, new_folder, nothing, write_csv
from clapeg.model import Library, Photo, Series, nice_date, plural
from clapeg.pixels import frames_of
from clapeg.recognise import SAME, Look, doubtful_labels, find_equal, look

PARTS = ("train", "validation", "test")
PART_WORDS = {
    "train": "train", "training": "train", "val": "validation", "valid": "validation", "validation": "validation",
    "dev": "validation", "test": "test", "testing": "test", "holdout": "test",
}  # fmt: skip


@dataclass(slots=True)
class Case:
    """One series or one photo."""

    item: Series | Photo
    patient: str
    folders: tuple[str, ...]
    facts: dict[str, str]
    links: list[tuple] = field(default_factory=list)  # equal links tie cases together
    label: str = ""
    given: str = ""  # the part it already is in, by folder name
    group: int = -1
    part: str = ""

    @property
    def key(self) -> str:
        """Place inside the dataset. The same on every computer, so the same seed gives the same split everywhere."""
        return "/".join((*self.folders, os.path.basename(self.paths[0])))

    @property
    def paths(self) -> list[str]:
        return self.item.paths if isinstance(self.item, Series) else [self.item.path]


# ---------------------------------------------------------------- what belongs together


def make_cases(library: Library, series: list[Series], photos: list[Photo], patients: dict[str, str]) -> list[Case]:
    cases = []
    for s in series:
        if not s.get("Rows"):
            continue  # reports, plans and other files without an image
        if s.modality == "NIfTI":
            facts = {
                "volume": s.name, "image size": f"{s.get('Columns')} x {s.get('Rows')} x {s.get('NumberOfFrames')}",
                "voxel size": " x ".join([*s.get("PixelSpacing").split("\\"), s.get("SliceThickness")]),
            }  # fmt: skip
        else:
            facts = {
            "sex": s.get("PatientSex"), "age": age_band(s), "type": s.modality, "manufacturer": s.get("Manufacturer"),
            "scanner": s.get("ManufacturerModelName"), "field strength": s.get("MagneticFieldStrength"),
            "slice thickness": s.get("SliceThickness"), "image size": f"{s.get('Columns')} x {s.get('Rows')}",
            }  # fmt: skip
        links: list[tuple] = [("series", s.uid)] if s.get("SeriesInstanceUID") else []
        if s.get("StudyInstanceUID"):
            links.append(("study", s.get("StudyInstanceUID")))
        patient = patients.get(s.first.path) or s.patient
        if patient:
            links.append(("patient", patient.casefold()))
        name = re.sub(r"[\W_]+", " ", s.get("PatientName")).casefold().strip()
        if name and s.get("PatientBirthDate") and s.get("PatientIdentityRemoved").upper() != "YES":
            links.append(("person", name, s.get("PatientBirthDate")))
        cases.append(Case(s, patient, folders_of(library.root, s.first.path), facts, links))
    for p in photos:
        facts = {"image size": f"{p.width} x {p.height}", "format": p.format, "camera": p.camera}
        patient = patients.get(p.path) or p.patient
        links = [("patient", patient.casefold())] if patient else []
        cases.append(Case(p, patient, folders_of(library.root, p.path), facts, links))
    find_labels(cases)
    return cases


def folders_of(root: str, path: str) -> tuple[str, ...]:
    return Path(path).relative_to(root).parts[:-1]


def age_band(s: Series) -> str:
    years = re.fullmatch(r"(\d{3})Y", s.get("PatientAge"))
    age = int(years[1]) if years else None
    born, seen = nice_date(s.get("PatientBirthDate")), nice_date(s.get("StudyDate"))
    if age is None and born and seen:
        age = (date.fromisoformat(seen) - date.fromisoformat(born)).days // 365
    if age is None or not 0 <= age < 120:
        return ""
    return "under 18" if age < 18 else "18 to 39" if age < 40 else "40 to 64" if age < 65 else "65 and over"


def find_labels(cases: list[Case]) -> None:
    """Many datasets keep the label in the folder name: tumour/, healthy/. Folders like train/ are not labels."""
    rest = []
    for case in cases:
        words = [PART_WORDS.get(f.casefold()) for f in case.folders]
        case.given = next((w for w in words if w), "")
        rest.append([f for f, w in zip(case.folders, words) if not w])
    for depth in range(4):
        counts = Counter(f[depth].casefold() if len(f) > depth else "" for f in rest)
        if len(counts) == 1 and "" not in counts:
            continue
        if 2 <= len(counts) <= 20 and "" not in counts and min(counts.values()) >= 5:
            for case, folders in zip(cases, rest):
                case.label = folders[depth].casefold()
        return


def tie(cases: list[Case], pairs: list[tuple[int, int]]) -> int:
    """Give every case the number of its group. Returns how many groups there are."""
    parent = list(range(len(cases)))

    def top(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first: dict[tuple, int] = {}
    for i, case in enumerate(cases):
        for link in case.links:
            parent[top(i)] = top(first.setdefault(link, i))
    for a, b in pairs:
        parent[top(b)] = top(a)
    numbers: dict[int, int] = {}
    for i, case in enumerate(cases):
        case.group = numbers.setdefault(top(i), len(numbers))
    return len(numbers)


# ---------------------------------------------------------------- dividing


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


# ---------------------------------------------------------------- what to know before training


def remarks(cases: list[Case], pairs: list[tuple[int, int]], altered: int, doubtful: int, skipped: bool) -> list[str]:
    """Traps in the data, one sentence each."""
    found = []
    if count := sum(cases[a].label != cases[b].label for a, b in pairs):
        text = "pair of equal images has two different labels" if count == 1 else "pairs of equal images have two different labels"
        found.append(f"{count:,} {text}: probably one of them is wrong. See “equal images.csv”.")
    if altered:
        text = "is a turned, mirrored or cropped version" if altered == 1 else "are turned, mirrored or cropped versions"
        found.append(f"{plural(altered, 'pair')} {text} of the same image, or neighbouring slices.")
    if doubtful:
        found.append(
            f"{plural(doubtful, 'label looks', 'labels look')} doubtful compared with similar images. Check “labels to check.csv”, worst first."
        )
    if skipped:
        found.append("There are too many images to search for turned, mirrored and cropped versions. Only plain copies were searched.")
    in_training = {c.group for c in cases if c.given == "train"}
    for part in ("validation", "test"):
        given = [c for c in cases if c.given == part]
        leaked = sum(c.group in in_training for c in given)
        if leaked:
            found.append(
                f"The folders already contain a split, and it leaks: {leaked:,} of {len(given):,} in “{part}” "
                f"({leaked / len(given):.0%}) show a person or image that is also in “train”. Results on it are too good."
            )
    found += shortcuts(cases)
    if missing := sum(not c.patient for c in cases if isinstance(c.item, Series)):
        found.append(f"{plural(missing, 'series has', 'series have')} no patient ID. Only the study and equal images tie them together.")
    if pictures := sum(not c.patient and isinstance(c.item, Photo) for c in cases):
        found.append(
            f"For {plural(pictures, 'picture')} the patient is unknown, and different slices of one patient cannot be recognised from the image. "
            "So one patient may be in training and test. Give the patients in a table (--patients), or use the original scans."
        )
    largest = Counter(c.group for c in cases).most_common(1)
    if largest and largest[0][1] > max(20, 0.3 * len(cases)):
        found.append(
            f"One group holds {largest[0][1]:,} of {len(cases):,} series or images. Check whether one ID was used for many people."
        )
    return found


def shortcuts(cases: list[Case]) -> list[str]:
    """Can a label be guessed without looking at the image? Then a model may learn that and not the disease."""
    found = []
    labelled = [c for c in cases if c.label]
    for name in dict.fromkeys(n for c in labelled for n in c.facts):
        values = Counter(c.facts.get(name, "") for c in labelled)
        strongest = (0.0, "")
        for label in sorted({c.label for c in labelled}):
            own = [c.facts.get(name, "") for c in labelled if c.label == label]
            rest = [c.facts.get(name, "") for c in labelled if c.label != label]
            for value, count in values.items():
                if count < max(5, 0.05 * len(labelled)):
                    continue
                here, there = own.count(value) / len(own), rest.count(value) / len(rest)
                if abs(here - there) > strongest[0]:
                    shown = value or "not stored"
                    text = f"{name.capitalize()} “{shown}”: {here:.0%} of “{label}”, but {there:.0%} of the other labels."
                    strongest = abs(here - there), text
        if strongest[0] >= 0.6:
            found.append(f"{strongest[1]} A model can learn this instead of the disease.")
    return found


def card(library: Library, cases: list[Case], notes: list[str], seed: int, shares: tuple[float, float, float]) -> str:
    """A dataset card: what the files can tell, and which questions only a person can answer."""
    parts = [p for p in PARTS if any(c.part == p for c in cases)]
    lines = ["# Dataset card", "", f"Written by clapeg {__version__} on {date.today()}. It contains no patient names or IDs.", ""]

    def table(head: str, rows: list[tuple[str, Callable[[list[Case]], object]]]) -> None:
        lines.extend([f"| {head} | {' | '.join(parts)} | all |", "| --- |" + " ---: |" * (len(parts) + 1)])
        for name, count in rows:
            values = [count([c for c in cases if c.part == p]) for p in parts] + [count(cases)]
            lines.append(f"| {name} | {' | '.join(f'{v:,}' for v in values)} |")
        lines.append("")

    size = [
        ("Independent groups", lambda cs: len({c.group for c in cs})),
        ("Patient IDs", lambda cs: len({c.patient for c in cs if c.patient})),
    ]
    size += [("Series or pictures", len), ("Image files", lambda cs: sum(len(c.paths) for c in cs))]
    lines += ["## Size", ""]
    table("", size)
    lines += ["## Read this first", "", *([f"- {n}" for n in notes] or ["Nothing conspicuous was found."]), ""]
    if any(c.label for c in cases):
        lines += ["## Labels (from the folder names)", ""]
        labels = sorted({c.label for c in cases})
        table("Label", [(v, lambda cs, v=v: sum(c.label == v for c in cs)) for v in labels])
    lines += ["## Composition", "", "Counted in series or pictures. “Not stored” means that nobody can check this for bias.", ""]
    for name in dict.fromkeys(n for c in cases for n in c.facts):
        counts = Counter(c.facts.get(name) or "Not stored" for c in cases)
        top = [v for v, _ in counts.most_common(8)]
        rows = [(v, lambda cs, v=v, n=name: sum((c.facts.get(n) or "Not stored") == v for c in cs)) for v in top]
        if len(counts) > len(top):
            rows.append(
                (
                    f"{len(counts) - len(top)} others",
                    lambda cs, t=set(top), n=name: sum((c.facts.get(n) or "Not stored") not in t for c in cs),
                )
            )
        table(name.capitalize(), rows)
    problems = Counter(f.code for c in cases for f in c.item.findings if f.level == "problem")
    if problems:
        from clapeg.checks import BRIEF

        lines += [
            "## Known faults",
            "",
            *(f"- {BRIEF.get(k, k.replace('-', ' ').capitalize())}: {n:,}" for k, n in problems.most_common()),
            "",
        ]
    lines += [
        "## How it was divided", "",
        f"Shares {' / '.join(f'{100 * s / sum(shares):.0f}' for s in shares)}, seed {seed}. A group is everything tied together by patient ID, "
        f"name and birth date, study, or equal look (similarity {SAME} or more). Groups are never cut. Label, manufacturer and sex are spread evenly.", "",
        "## To be answered by you", "",
        *(f"- {q}" for q in (
            "What is the data meant for, and what should it not be used for?", "Where does it come from, and who agreed to its use?",
            "Who made the labels, how, and how often did they agree?", "Which patients were left out, and why?",
            "Which groups of people are missing or rare?")), "",
    ]  # fmt: skip
    return "\n".join(lines)


# ---------------------------------------------------------------- everything together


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
