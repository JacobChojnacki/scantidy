"""One line per person: which kinds of images there are, and which are missing.

Whoever trains a model on several kinds of images needs the patients who have all of them. A list of files does not
show that.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

from scantidy.fields import find_fact
from scantidy.model import Library, Series


@dataclass
class Holdings:
    """What every person has: person in small letters -> column -> series."""

    columns: list[str]  # the most common first, then segmentations
    of: dict[str, dict[str, list[Series]]] = field(repr=False)
    column: dict[int, str] = field(repr=False)  # id of a series -> its column


def holdings(library: Library) -> Holdings:
    """Counted once per library."""
    if library.has is None:
        library.has = count_holdings(library)
    return library.has


def count_holdings(library: Library) -> Holdings:
    """Columns are sequence names where a folder uses them for many people (flair, t1ce), and otherwise kinds (CT, Slide)."""
    who: dict[tuple[str, str], set[str]] = defaultdict(set)
    whole: dict[str, set[str]] = defaultdict(set)
    for s in library.series:
        if person := library.person(s).casefold():
            who[s.kind, s.name.casefold()].add(person)
            whole[s.kind].add(person)

    def column_of(s: Series) -> str:
        share = 0.02 if s.is_volume else 0.5  # descriptions of scanners differ too much, unless one protocol was used for all
        named = len(who[s.kind, s.name.casefold()]) > max(1, share * len(whole[s.kind]))
        return s.name if named and s.name != "Unnamed series" else s.kind

    of: dict[str, dict[str, list[Series]]] = defaultdict(lambda: defaultdict(list))
    column, masks, seen = {}, {}, Counter[str]()
    shown: dict[str, str] = {}
    for s in library.series:
        name = shown.setdefault(column_of(s).casefold(), column_of(s))  # FLAIR and flair are one column
        column[id(s)] = name
        masks[name] = s.is_mask
        if person := library.person(s).casefold():
            seen[name] += name not in of[person]
            of[person][name].append(s)
    return Holdings(sorted(seen, key=lambda n: (masks[n], -seen[n], n.casefold())), {p: dict(c) for p, c in of.items()}, column)


def main_columns(library: Library, most: int) -> list[str]:
    """What gets a column in the window: the most common, in the usual order."""
    has = holdings(library)
    count = Counter(column for columns in has.of.values() for column in columns)
    common = {name for name, _ in count.most_common(most)}
    return [name for name in has.columns if name in common]


def is_dataset(library: Library) -> bool:
    """Do most patients have the same kinds of images? Only then does a table of patients say more than a list of scans."""
    has = holdings(library)
    count = Counter(column for columns in has.of.values() for column in columns)
    return len(has.of) > 1 and sum(2 * n >= len(has.of) for n in count.values()) > 1


def who_has(library: Library, needs: Iterable[str]) -> set[str]:
    """People who have all of this: columns such as flair or Slide, or something in a table, such as IDH."""
    has = holdings(library)
    people = set(has.of)
    for need in needs:
        column = next((c for c in has.columns if c.casefold() == need.casefold()), None)
        fact = None if column else find_fact(need, library)
        if column:
            people &= {p for p, columns in has.of.items() if column in columns}
        elif fact:
            people &= set(fact.found)
        else:
            raise ValueError(f"Nobody here has “{need}”. There is: {', '.join([*has.columns, *(f.title for f in library.facts[:12])])}.")
    return people
