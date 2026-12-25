"""One person, two IDs: scans from one archive and slides from another rarely use the same number.

Such collections come with a table that says which numbers belong together. If one lies in the folder, it is used.
Joining two strangers would be worse than not joining, so a table counts only if it leaves no doubt.
"""

from __future__ import annotations

import csv
import os
import re

from itertools import combinations

from scantidy.model import Library

LARGEST = 20_000_000  # bytes; tables of patients are small
FEWEST = 2  # patients that both columns must know


def link_people(library: Library, files: dict[str, tuple[int, int]]) -> None:
    known = {s.patient.casefold() for s in library.series} | {p.patient.casefold() for p in library.photos}
    known.discard("")
    facts = facts_of_patients(library)
    for path in sorted(files):
        if len(known) < 2 or not path.lower().endswith((".csv", ".tsv")) or files[path][0] > LARGEST:
            continue
        joined = read_links(path, known, facts)
        if any(a.casefold() in known and b.casefold() in known for a, b in joined):
            library.people_from.append(os.path.relpath(path, library.root))
            for a, b in joined:
                name = library.people.get(a.casefold()) or library.people.get(b.casefold()) or a
                for one in (a, b):
                    if one.casefold() in known:
                        library.people.setdefault(one.casefold(), name)


def facts_of_patients(library: Library) -> dict[str, tuple[str, str]]:
    """Sex and birth date, to notice when a table would join two different people."""
    return {s.patient.casefold(): (s.get("PatientSex"), s.get("PatientBirthDate")) for s in library.series if s.patient}


def read_links(path: str, known: set[str], facts: dict[str, tuple[str, str]]) -> list[tuple[str, str]]:
    """Pairs of IDs that mean the same person. Empty if the table does not say it clearly."""
    try:
        with open(path, newline="", encoding="utf-8-sig") as stream:
            first = stream.readline()
            stream.seek(0)
            mark = max(",;\t", key=first.count)
            head, *rows = csv.reader(stream, delimiter=mark)
    except (OSError, ValueError, csv.Error):  # empty, not a table, or in an old encoding
        return []
    columns = [[r[c].strip() if c < len(r) else "" for r in rows] for c in range(len(head))]
    good = [c for c in columns if len(known & {v.casefold() for v in c}) >= FEWEST]
    pairs: list[tuple[str, str]] = []
    for a, b in combinations(good, 2):
        both = list(dict.fromkeys((x, y) for x, y in zip(a, b) if x and y))
        if same_person(both, facts):
            pairs += both
    return pairs


def same_person(pairs: list[tuple[str, str]], facts: dict[str, tuple[str, str]]) -> bool:
    """Two columns name the same people if each ID has one partner and the two kinds of ID look different.

    Two IDs of the same kind in one row are two people, as a patient and the healthy person compared with him.
    """
    left, right = {a.casefold() for a, _ in pairs}, {b.casefold() for _, b in pairs}
    if not pairs or not len(left) == len(right) == len(pairs) or {look(a) for a in left} & {look(b) for b in right}:
        return False
    return not any(x and y and x != y for a, b in pairs for x, y in zip(facts.get(a.casefold(), ()), facts.get(b.casefold(), ())))


def look(number: str) -> str:
    """TCGA-02-0085 -> tcga-0-0"""
    return re.sub(r"\d+", "0", number)
