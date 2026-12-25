"""Tables that lie next to the images: what they say about the patients, such as IDH status, age or diagnosis.

Volumes such as NIfTI hold nothing but the image. What is known about the patients is then in a CSV file. Two shapes
are understood: one row per patient with a column for each fact, and one row per fact (patient, name, value).
"""

from __future__ import annotations

import csv
import os
import re

from collections import Counter, defaultdict
from collections.abc import Iterator

from scantidy.fields import Fact
from scantidy.model import Library

LARGEST = 20_000_000  # bytes; tables of patients are small
FEWEST = 2  # patients a table must know
MOST = 30  # different words in one column; with more it holds names or notes, not groups
MOST_NAMED = 500  # the same if each row names its fact: every mutation of a gene is written differently
NAMES = {"name", "variable", "attribute", "marker", "feature", "parameter", "key", "test", "field"}
VALUES = {"value", "result"}
GROUPS = {"group", "category", "type", "class"}
UNKNOWN = {"", "na", "n/a", "nan", "null", "none", "unknown", "not available", "?", "-", "--"}


def table_files(files: dict[str, tuple[int, int]]) -> list[str]:
    return [path for path in sorted(files) if path.lower().endswith((".csv", ".tsv")) and files[path][0] <= LARGEST]


def open_table(path: str) -> tuple[list[str], list[list[str]]]:
    """(names of the columns, columns). Empty for anything that is no table, or in an old encoding."""
    try:
        with open(path, newline="", encoding="utf-8-sig") as stream:
            first = stream.readline()
            stream.seek(0)
            head, *rows = csv.reader(stream, delimiter=max(",;\t", key=first.count))
    except (OSError, ValueError, csv.Error):
        return [], []
    return [h.strip() for h in head], [[r[c].strip() if c < len(r) else "" for r in rows] for c in range(len(head))]


def read_facts(library: Library, files: dict[str, tuple[int, int]]) -> list[Fact]:
    """Everything the tables in the folder say about the patients in it, in the order of the tables."""
    names = {i.patient.casefold(): library.person(i).casefold() for i in library.items if i.patient}
    names |= {person.casefold(): person.casefold() for person in library.people.values()}
    found: dict[str, Fact] = {}
    if len(set(names.values())) < FEWEST:
        return []
    for path in table_files(files):
        source = os.path.relpath(path, library.root).replace(os.sep, "/")
        for title, values, most, group in facts_in(*open_table(path), names):
            if not worth_choosing(values, len(set(names.values())), most):
                continue
            known = found.get(title.casefold())
            if known and len(known.found) >= len(values):
                title = f"{title} ({source})"  # the table that knows more patients has the short name
            elif known:
                known.title = known.tag = f"{known.title} ({known.source})"
                found[known.title.casefold()] = known
            words = {v for said in values.values() for v in said}
            numbers = sum(bool(re.match(r"-?\d+(\.\d+)?( [a-z]|$)", v)) for v in words) >= 0.9 * len(words)
            found[title.casefold()] = Fact(title, title, "DS" if numbers else "LO", values, source=source, group=group, who=library.person)
    return sorted(found.values(), key=lambda f: f.source)


def facts_in(
    head: list[str], columns: list[list[str]], names: dict[str, str]
) -> Iterator[tuple[str, dict[str, tuple[str, ...]], int, str]]:
    """(name of the fact, person -> values, how many different words it may have, group in the table)"""
    who = patient_column(head, columns, names)
    if who is None:
        return
    people = [names.get(v.casefold(), "") for v in columns[who]]
    small = [h.casefold() for h in head]
    name, value, group = (next((i for i, h in enumerate(small) if h in words), None) for words in (NAMES, VALUES, GROUPS))
    if name is not None and value is not None and max(Counter(filter(None, people)).values()) > 1:
        kinds = [""] * len(people) if group is None else columns[group]
        several = Counter(n.casefold() for n, _ in {(n, k) for n, k in zip(columns[name], kinds)})
        rows: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
        group_of: dict[str, str] = {}
        for person, title, kind, said in zip(people, columns[name], kinds, columns[value]):
            title = f"{title} ({kind.lower()})" if several[title.casefold()] > 1 and kind else title
            group_of.setdefault(title, kind)
            rows[title][0].append(person)
            rows[title][1].append(said)
        for title, (whose, values) in rows.items():
            if title:
                yield title, by_person(whose, values), MOST_NAMED, group_of[title]
        return
    for c, title in enumerate(head):
        if c != who and title and not is_ids(columns[c], names):
            yield title.replace("_", " "), by_person(people, columns[c]), MOST, ""


def patient_column(head: list[str], columns: list[list[str]], names: dict[str, str]) -> int | None:
    """The column with the patients. Bare numbers could be anything, so most of the column has to be known, or its name says it."""
    best, most = None, FEWEST - 1
    for c, column in enumerate(columns):
        there = {v.casefold() for v in column if v}
        known = len(there & names.keys())
        named = re.search(r"patient|subject|person|case|\bid\b", head[c].replace("_", " "), re.IGNORECASE)
        if known > most and (named or (known >= 0.5 * len(there) and not all(v.isdigit() for v in there))):
            best, most = c, known
    return best


def is_ids(column: list[str], names: dict[str, str]) -> bool:
    there = {v.casefold() for v in column if v}
    return len(there & names.keys()) >= FEWEST and not all(v.isdigit() for v in there)


def by_person(people: list[str], values: list[str]) -> dict[str, tuple[str, ...]]:
    said: dict[str, dict[str, None]] = defaultdict(dict)
    for person, value in zip(people, values):
        if person and value.casefold() not in UNKNOWN:
            said[person][" ".join(value.split())[:200]] = None
    return {person: tuple(v) for person, v in said.items()}


def worth_choosing(values: dict[str, tuple[str, ...]], everyone: int, most: int) -> bool:
    """Not paths, not notes, and not the same for everybody."""
    words = {v for said in values.values() for v in said}
    if not words or (len(words) == 1 and len(values) >= everyone):
        return False
    if any(re.search(r"[/\\].*\.\w+$|\.(gz|svs|dcm|nii|png|jpe?g|tiff?)$", v) for v in list(words)[:20]):
        return False
    return len(words) <= most or all(re.match(r"-?\d", v) for v in words)


def main_facts(library: Library, most: int = 4) -> list[Fact]:
    """What divides the patients into a few groups and is known for most of them. These get a button of their own."""
    everyone = len({library.person(i) for i in library.items} - {""})
    return [f for f in library.facts if 2 <= len(f.groups()) <= 6 and len(f.found) >= 0.5 * everyone][:most]
