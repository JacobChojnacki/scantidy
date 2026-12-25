"""Can a model guess the answer without looking at the disease?

If nearly everyone with an IDH mutation was scanned in one hospital, a model learns to recognise the hospital. It looks good in
every test on the same data and fails in the next hospital. So for each fact and each setting of the scanner, this counts how
often the setting alone gives the right answer.
"""

from __future__ import annotations

import re

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from scantidy.fields import Fact
from scantidy.model import Library, Series
from scantidy.save.files import never, nothing
from scantidy.settings import SETTINGS

FEWEST = 20  # patients
FEWEST_IN_GROUP = 5
TELLS = 0.65  # guessed right this often, when guessing blindly would be right in half (for two groups)
SURE = 0.01  # how often chance alone may look like this, for all comparisons of one fact together
TRIES = 2000
PLACES = re.compile(r"\b(site|cent(er|re)|hospital|institut\w+|scanner|manufacturer|vendor|cohort|batch)\b", re.IGNORECASE)
Watch = Callable[[int, int], None]


@dataclass(frozen=True)
class Shortcut:
    """A setting that gives the answer away."""

    fact: str  # IDH
    by: str  # Field strength
    right: float  # how often it is right, each group counting the same
    blind: float  # and how often without knowing anything
    example: str  # "DU: 12 of 13 mutant"

    def text(self) -> str:
        return (
            f"{self.by} alone tells {self.fact} right in {100 * self.right:.0f} of 100 patients, blind guessing in {100 * self.blind:.0f}. "
            f"For example {self.example}. A model could learn this and not the disease."
        )


def find_shortcuts(
    library: Library, series: Iterable[Series], facts: Iterable[Fact], progress: Watch = nothing, stop: Callable[[], bool] = never
) -> list[Shortcut]:
    """The strongest one per setting and fact, the most telling first."""
    series, facts = list(series), list(facts)
    known = traits(library, series)
    found = []
    for n, fact in enumerate(facts):
        if stop():
            return []
        answer = {p: said[0] for p in known if len(said := fact.about(p)) == 1}
        titles = {title for own in known.values() for title in own}
        values = {title: {own.get(title, "") for own in known.values()} for title in titles}
        kinds = {
            title for title, different in values.items() if len(different) > 1 and title != fact.title
        }  # the same everywhere tells nothing
        for title in sorted(kinds):
            made = compare({p: (known[p].get(title) or "not stored", a) for p, a in answer.items()}, SURE / max(1, len(kinds)))
            if made:
                found.append(Shortcut(fact.title, title, *made))
        progress(n + 1, len(facts))
    return sorted(found, key=lambda s: s.blind - s.right)


def traits(library: Library, series: list[Series]) -> dict[str, dict[str, str]]:
    """Patient -> what is known without looking at the images: scanner, size of the images, hospital in the patient ID, folder."""
    seen: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for s in series:
        if s.is_mask or not (person := library.person(s).casefold()):
            continue
        own = seen[person]
        for setting in SETTINGS:
            if value := setting.of(s):
                own[setting.title].add(value)
        if s.get("Rows") and s.modality != "Slide":
            own["Image size"].add(f"{s.get('Columns')} × {s.get('Rows')}")
            own["Pixel size"].add(s.get("PixelSpacing").replace("\\", " × "))
    for fact in library.facts:  # also what a table says about where the images come from
        if PLACES.search(fact.title):
            for person in seen:
                seen[person][fact.title] |= set(fact.about(person))
    called = library.ids_of_people()
    ids = {person: [person, *called.get(person, ())] for person in seen}
    for title, values in parts_of_ids(ids).items():
        for person, value in values.items():
            seen[person][title].add(value)
    return {person: {title: ", ".join(sorted(v)) for title, v in own.items()} for person, own in seen.items()}


def parts_of_ids(ids: dict[str, list[str]]) -> dict[str, dict[str, str]]:
    """Archives write the hospital into the ID: TCGA-DU-6399. A part that many patients share is one trait, by its place in the ID."""
    parts: dict[tuple[str, int], dict[str, str]] = defaultdict(dict)
    starts: dict[tuple[str, int, str], str] = {}
    for person, own in ids.items():
        for name in dict.fromkeys(i.casefold() for i in own):
            pieces = re.split(r"[-_. ]+", name)
            for n, piece in enumerate(pieces[:-1] if len(pieces) > 1 else []):  # the last one is the person
                parts[pieces[0] if n else "", n].setdefault(person, piece.upper())
                starts.setdefault((pieces[0] if n else "", n, piece.upper()), "-".join(pieces[: n + 1]).upper())
    found = {}
    for (start, n), values in parts.items():
        different = len(set(values.values()))
        if 2 <= different <= len(values) / 3:
            common = Counter(values.values()).most_common(1)[0][0]
            found[f"Part {n + 1} of the patient ID ({starts[start, n, common]}-…)"] = values
    return found


def compare(pairs: dict[str, tuple[str, str]], sure: float) -> tuple[float, float, str] | None:
    """(how often right, how often by blind guessing, an example), or None if there is nothing to worry about."""
    size: dict[str, int] = defaultdict(int)
    for _, answer in pairs.values():
        size[answer] += 1
    answers = sorted(a for a, n in size.items() if n >= FEWEST_IN_GROUP)
    used = [(value, answer) for value, answer in pairs.values() if answer in answers]
    values = sorted({v for v, _ in used})
    if len(used) < FEWEST or len(answers) < 2 or len(values) < 2:
        return None
    row = np.array([values.index(v) for v, _ in used])
    column = np.array([answers.index(a) for _, a in used])
    shape = len(values), len(answers)

    def table(shuffled: np.ndarray) -> np.ndarray:
        return np.bincount(row * shape[1] + shuffled, minlength=shape[0] * shape[1]).reshape(shape)

    counts = table(column)
    right, blind = guessed_right(counts), 1 / shape[1]
    if right < blind + (TELLS - 0.5) * 2 * (1 - blind):
        return None
    dice = np.random.default_rng(0)
    luck = sum(guessed_right(table(dice.permutation(column))) >= right for _ in range(TRIES))
    if (luck + 1) / (TRIES + 1) > sure:
        return None
    share = counts / counts.sum(axis=0)
    clear = np.sort(share, axis=1)
    best = int(np.argmax(clear[:, -1] - clear[:, -2]))  # where most patients can be told apart
    most = int(np.argmax(share[best]))
    return right, blind, f"{values[best]}: {counts[best, most]:,} of {counts[best].sum():,} {answers[most]}"


def guessed_right(counts: np.ndarray) -> float:
    """Guess everyone's answer from all others with the same value. Each group counts the same, whatever its size.

    Where one patient more or less turns the guess around, the value says nothing, and only blind guessing is left.
    """
    total = counts.sum(axis=0).astype(float)
    blind = 1 / counts.shape[1]
    with_all = counts / total
    right = np.zeros(counts.shape[1])
    for one in range(counts.shape[1]):
        without = with_all.copy()
        without[:, one] = np.maximum(counts[:, one] - 1, 0) / max(total[one] - 1, 1)
        chance = np.zeros(len(counts))
        chance[with_all[:, one] >= with_all.max(axis=1)] = blind
        sure = (without[:, one] >= without.max(axis=1)) & (without[:, one] > 0)
        chance[sure] = 1 / (without[sure] >= without[sure].max(axis=1, keepdims=True)).sum(axis=1)
        right[one] = (counts[:, one] * chance).sum() / total[one]
    return float(right.mean())
