"""What to know about a dataset before training on it."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from datetime import date
from functools import partial
from pathlib import Path

from scantidy import __version__
from scantidy.fields import UNKNOWN
from scantidy.learn.cases import Case, kinds_of, parts_of
from scantidy.learn.recognise import SAME
from scantidy.model import Library, Photo, Series, plural


def remarks_on_people(library: Library, cases: list[Case]) -> list[str]:
    """Who has several IDs, and who has which kinds of images."""
    found = []
    double = Counter(library.person(i) for i in {c.item.patient.casefold(): c.item for c in cases if c.item.patient}.values())
    if several := sum(n > 1 for n in double.values()):
        tables = " and ".join(f"“{Path(t).as_posix()}”" for t in library.people_from)
        found.append(
            f"{plural(several, 'patient has', 'patients have')} more than one ID here. They were joined with the help of {tables}."
        )
    groups = in_groups(cases)
    kinds = Counter(kinds_of(g) for g in groups)
    for kind, count in kinds.most_common() if len(kinds) > 1 else ():
        where = Counter(g[0].part for g in groups if kinds_of(g) == kind)
        shown = ", ".join(f"{where[p]:,} in {p}" for p in parts_of(cases))
        found.append(f"{kind.replace(', ', ' and ')}: {plural(count, 'patient')}, {shown}.")
    return found


def remarks_on_facts(facts: list[str], cases: list[Case]) -> list[str]:
    """How well each fact from a table was spread, in patients: "IDH in train / validation / test: mutant 62 / 13 / 14"."""
    people = {(c.group, c.patient): c for c in cases}.values()
    parts = parts_of(cases)
    found = []
    for number, fact in enumerate(facts):
        counts = Counter((c.about[number], c.part) for c in people)
        order = sorted({said for said, _ in counts}, key=lambda v: (v == UNKNOWN, -sum(counts[v, p] for p in parts), v))
        shown = ", ".join(f"{said} {' / '.join(f'{counts[said, p]:,}' for p in parts)}" for said in order)
        found.append(f"{fact} in {' / '.join(parts)}: {shown}.")
    return found


def in_groups(cases: list[Case]) -> list[list[Case]]:
    groups: dict[int, list[Case]] = defaultdict(list)
    for case in cases:
        groups[case.group].append(case)
    return list(groups.values())


def remark_on_altered(altered: int) -> list[str]:
    text = "is a turned, mirrored or cropped version" if altered == 1 else "are turned, mirrored or cropped versions"
    return [f"{plural(altered, 'pair')} {text} of the same image, or neighbouring slices. They were kept together."] if altered else []


def remarks(cases: list[Case], pairs: list[tuple[int, int]], doubtful: int, skipped: bool) -> list[str]:
    """Traps in the data, one sentence each."""
    found = []
    if count := sum(cases[a].label != cases[b].label for a, b in pairs):
        text = "pair of equal images has two different labels" if count == 1 else "pairs of equal images have two different labels"
        found.append(f"{count:,} {text}: probably one of them is wrong. See “equal images.csv”.")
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


def how_many(fact: str, values: set[str], cases: list[Case]) -> int:
    return sum((c.facts.get(fact) or "Not stored") in values for c in cases)


def with_kinds(kinds: str, cases: list[Case]) -> int:
    return sum(kinds_of(g) == kinds for g in in_groups(cases))


def with_label(label: str, cases: list[Case]) -> int:
    return sum(c.label == label for c in cases)


def rounds(folds: int) -> str:
    return (
        f"{folds} rounds: in round 1, test on fold 1 and train on all others, in round 2 test on fold 2, and so on. "
        f"Everyone is tested once. The result is the mean of the {folds} rounds."
    )


def card(
    library: Library,
    cases: list[Case],
    notes: list[str],
    seed: int,
    shares: tuple[float, float, float],
    facts: Sequence[str] = (),
    folds: int = 0,
) -> str:
    """A dataset card: what the files can tell, and which questions only a person can answer."""
    parts = parts_of(cases)
    how = rounds(folds) if folds else f"Shares {' / '.join(f'{100 * s / sum(shares):.0f}' for s in shares)}."
    lines = ["# Dataset card", "", f"Written by scantidy {__version__} on {date.today()}. It contains no patient names or IDs.", ""]

    def table(head: str, rows: list[tuple[str, Callable[[list[Case]], object]]]) -> None:
        lines.extend([f"| {head} | {' | '.join(parts)} | all |", "| --- |" + " ---: |" * (len(parts) + 1)])
        for name, count in rows:
            values = [count([c for c in cases if c.part == p]) for p in parts] + [count(cases)]
            lines.append(f"| {name} | {' | '.join(f'{v:,}' for v in values)} |")
        lines.append("")

    size: list[tuple[str, Callable[[list[Case]], object]]] = [
        ("Independent groups", lambda cs: len({c.group for c in cs})),
        ("Patient IDs", lambda cs: len({c.patient for c in cs if c.patient})),
    ]
    kinds = sorted({kinds_of(g) for g in in_groups(cases)})
    if len(kinds) > 1:
        size += [(f"Groups with {k}", partial(with_kinds, k)) for k in kinds]
    size += [("Series or pictures", len), ("Image files", lambda cs: sum(len(c.paths) for c in cs))]
    lines += ["## Size", ""]
    table("", size)
    lines += ["## Read this first", "", *([f"- {n}" for n in notes] or ["Nothing conspicuous was found."]), ""]
    if any(c.label for c in cases):
        lines += ["## Labels (from the folder names)", ""]
        labels = sorted({c.label for c in cases})
        table("Label", [(v, partial(with_label, v)) for v in labels])
    lines += ["## Composition", "", "Counted in series or pictures. “Not stored” means that nobody can check this for bias.", ""]
    for name in dict.fromkeys(n for c in cases for n in c.facts):
        counts = Counter(c.facts.get(name) or "Not stored" for c in cases)
        top = [v for v, _ in counts.most_common(8)]
        rows: list[tuple[str, Callable[[list[Case]], object]]] = [(v, partial(how_many, name, {v})) for v in top]
        if len(counts) > len(top):
            others = set(counts) - set(top)
            rows.append((f"{len(others)} others", partial(how_many, name, others)))
        table(name.capitalize(), rows)
    problems = Counter(f.code for c in cases for f in c.item.findings if f.level == "problem")
    if problems:
        from scantidy.check.library import BRIEF

        lines += [
            "## Known faults",
            "",
            *(f"- {BRIEF.get(k, k.replace('-', ' ').capitalize())}: {n:,}" for k, n in problems.most_common()),
            "",
        ]
    lines += [
        "## How it was divided", "",
        f"{how} Seed {seed}. A group is everything tied together by patient ID, "
        f"name and birth date, study, or equal look (similarity {SAME} or more). Groups are never cut. {', '.join(['Label', 'kinds of images', 'manufacturer', 'sex', *facts])} are spread evenly.", "",
        "## To be answered by you", "",
        *(f"- {q}" for q in (
            "What is the data meant for, and what should it not be used for?", "Where does it come from, and who agreed to its use?",
            "Who made the labels, how, and how often did they agree?", "Which patients were left out, and why?",
            "Which groups of people are missing or rare?")), "",
    ]  # fmt: skip
    return "\n".join(lines)
