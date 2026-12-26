"""What a dataset can be divided by: a column of a table, the scanner, the hospital in the patient ID, the folder, any DICOM field."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence

from scantidy.fields import MOST_GROUPS, UNKNOWN, Fact, Field, find_fact, find_field, read_field
from scantidy.learn.cases import Case, folders_of
from scantidy.learn.shortcuts import parts_of_ids
from scantidy.model import Library, Photo, Series
from scantidy.read.tables import main_facts
from scantidy.save.files import never, nothing
from scantidy.settings import SETTINGS

SHORT = {"sex": "PatientSex", "age": "PatientAge", "date": "StudyDate", "hospital": "InstitutionName"}  # if no table has such a column
OFTEN_ASKED = ("PatientSex", "PatientAge", "StudyDate")
BANDS = 4  # numbers such as an age are spread evenly in four groups of the same size
OTHERS = "others"
MOST_TOLD = 40


def traits_here(
    library: Library,
    series: Sequence[Series],
    photos: Sequence[Photo] = (),
    progress: Callable[[int, int], None] = nothing,
    stop: Callable[[], bool] = never,
) -> list[Field]:
    """What differs here and is known already, without reading files again."""
    main = main_facts(library)
    tables: list[Field] = [f.fresh() for f in (*main, *(f for f in library.facts if f not in main)) if f.ranged or f.spreads][:MOST_TOLD]
    found = [*tables, *of_scans(library, series), *of_names(library, [*series, *photos])]
    often = [find_field(k) for k in OFTEN_ASKED if any(s.get(k) for s in series)]
    found += [read_field(library, f, progress, stop) for f in often]
    return list({f.title.casefold(): f for f in reversed(found)}.values())[::-1]  # the first of each name


def of_scans(library: Library, series: Iterable[Series]) -> list[Field]:
    """How the scans of a patient were made. What occurs most often comes first."""
    seen: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    for s in series:
        for setting in () if s.is_mask else SETTINGS:
            if value := setting.of(s):
                seen[setting.title][name_of(library, s)][value] += 1
    return [derived(library, s.title, seen[s.title], "DS" if s.unit else "LO") for s in SETTINGS if len(different(seen[s.title])) > 1]


def of_names(library: Library, items: Sequence[Series | Photo]) -> list[Field]:
    """What the patient IDs and the folders say: the hospital in TCGA-DU-6399, or a folder for each site."""
    called = library.ids_of_people()
    people = {p.casefold(): None for i in items if (p := library.person(i))}
    ids = {person: [person, *called.get(person, ())] for person in people}
    found: list[Field] = [
        derived(library, title, {p: Counter([v]) for p, v in values.items()}, "LO") for title, values in sorted(parts_of_ids(ids).items())
    ]
    folders = [(name_of(library, i), folders_of(library.root, i.paths[0] if isinstance(i, Series) else i.path)) for i in items]
    for depth in range(4):
        there: dict[str, Counter[str]] = defaultdict(Counter)
        for name, parts in folders:
            if len(parts) > depth:
                there[name][parts[depth]] += 1
        if (count := len(different(there))) != 1:
            return [*found, derived(library, "Folder", there, "LO")] if 1 < count <= max(2, len(there) / 2) else found
    return found


def name_of(library: Library, item: Series | Photo) -> str:
    return (library.person(item) or (item.uid if isinstance(item, Series) else item.path)).casefold()


def different(seen: dict[str, Counter[str]]) -> set[str]:
    return {value for own in seen.values() for value in own}


def derived(library: Library, title: str, seen: dict[str, Counter[str]], vr: str) -> Fact:
    values = {name: tuple(v for v, _ in own.most_common()) for name, own in seen.items()}
    return Fact(title, title, vr, values, who=lambda item: name_of(library, item))


def find_trait(
    name: str,
    library: Library,
    series: Sequence[Series],
    photos: Sequence[Photo] = (),
    progress: Callable[[int, int], None] = nothing,
    stop: Callable[[], bool] = never,
) -> Field:
    """By the name of a column, of a setting (manufacturer, field), “Folder”, “Part 2 of the patient ID”, or of any DICOM field."""
    if fact := find_fact(name, library):
        return fact
    plain = " ".join(name.replace("_", " ").split()).casefold()
    plain = next((s.title.casefold() for s in SETTINGS if s.word == plain), plain)
    near = [*of_scans(library, series), *of_names(library, [*series, *photos])]
    for same in (lambda title: title == plain, lambda title: title.split(" (")[0] == plain.split(" (")[0]):
        if found := next((f for f in near if same(f.title.casefold())), None):
            return found
    if plain in {s.title.casefold() for s in SETTINGS} or plain == "folder":
        raise ValueError(f"“{name}” is the same for all of them, or not stored, so nothing can be divided by it.")
    try:
        asked = find_field(SHORT.get(plain, name))
    except ValueError as error:
        there = ", ".join(f.title for f in traits_here(library, series, photos)[:12])
        raise ValueError(f"{error} There is: {there or 'nothing to divide by'}.") from None
    found = read_field(library, asked, progress, stop)
    if not any(found.of(s) for s in series):
        raise ValueError(f"No scan here has {found.title}.")
    return found


def said_of(trait: Field, case: Case) -> tuple[str, ...]:
    if isinstance(trait, Fact):
        return (trait.about(case.patient) if case.patient else ()) or trait.of(case.item)  # type: ignore[arg-type]
    return (trait.of(case.item) or ()) if isinstance(case.item, Series) else ()


def values_of(trait: Field, members: Iterable[Case]) -> list[str]:
    """Everything the scans of these cases say, the most common first. Segmentations have nothing of their own to say."""
    members = list(members)
    scans = [c for c in members if c.kind != "Segmentation"] or members
    return [v for v, _ in Counter(v for c in scans for v in said_of(trait, c)).most_common()]


def in_bands(trait: Field, values: list[str]) -> Callable[[str], str]:
    """Few enough groups to spread evenly: numbers as four ranges, rare words as “others”."""
    known = [v for v in values if v != UNKNOWN]
    counts = Counter(known)
    if len(counts) <= MOST_GROUPS:
        return lambda value: value
    if trait.ranged and (numbers := sorted(n for v in known if (n := trait.number(v)) is not None)):
        cuts = sorted({numbers[len(numbers) * k // BANDS - 1] for k in range(1, BANDS)} - {numbers[-1]})
        shown = [trait.show(c) for c in cuts]
        names = [f"up to {shown[0]}", *(f"over {a} to {b}" for a, b in zip(shown, shown[1:])), f"over {shown[-1]}"] if cuts else ["all"]

        def band(value: str) -> str:
            number = trait.number(value)
            return UNKNOWN if number is None else names[bisect_left(cuts, number)]

        return band
    if len(counts) > 0.5 * len(known):
        raise ValueError(f"“{trait.title}” has {len(counts):,} different values, nearly one for each patient. It cannot be spread evenly.")
    common = {v for v, _ in counts.most_common(MOST_GROUPS - 1)}
    return lambda value: value if value in common or value == UNKNOWN else OTHERS
