"""Which patient goes to training, validation and test: by chance, whole hospitals, chosen ones, the newest, or each group in turn.

Whatever the way, cases that were tied together before (one person, one image) are never separated.
"""

from __future__ import annotations

import hashlib

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from scantidy.fields import MOST_GROUPS, UNKNOWN, Field, wish
from scantidy.learn.cases import PARTS, Case, fold, in_groups, kinds_of, parts_of
from scantidy.learn.traits import OTHERS, values_of
from scantidy.model import Library, plural

CHANCE, GROUPS, CHOSEN, LAST, EACH = WAYS = ("chance", "groups", "chosen", "last", "each")
MOST_ROUNDS = 20
FEWEST_IN_ROUND = 5  # patients; smaller hospitals are tested together
TRIES = 200
WORK = 20_000  # blocks looked at when whole groups are divided


@dataclass(frozen=True)
class Plan:
    """How to divide. The same plan and the same images give the same split."""

    shares: tuple[float, ...] = (70, 15, 15)
    folds: int = 0  # rounds instead of one validation set
    hold: float = 0  # with rounds: percent kept apart as a final test
    seed: int = 0
    even: tuple[str, ...] = ()  # what else to spread evenly
    way: str = CHANCE
    by: str = ""  # the hospital, the scanner, a date
    test: tuple[str, ...] = ()  # with CHOSEN: the values that make the test

    def check(self) -> None:
        if self.way not in WAYS:
            raise ValueError(f"There is no way “{self.way}”. There is: {', '.join(WAYS)}.")
        if self.way != CHANCE and not self.by:
            raise ValueError("Say by what to divide, for example the manufacturer.")
        if self.way == CHOSEN and not self.test:
            raise ValueError("Choose who is the test.")
        if self.folds and not 2 <= self.folds <= MOST_ROUNDS:
            raise ValueError(f"Between 2 and {MOST_ROUNDS} rounds are possible.")
        if not 0 <= self.hold <= 80:
            raise ValueError("Between 0 and 80 % can be kept as a test.")
        if not self.folds and (len(self.shares) != 3 or min(self.shares) < 0 or not self.shares[0]):
            raise ValueError("Shares must be positive numbers, and training needs a part.")
        if self.way == LAST and not (self.hold if self.folds else self.shares[2]):
            raise ValueError("Say how many percent are the test.")

    @property
    def sizes(self) -> dict[str, float]:
        """Part -> its share. Of chosen patients nobody knows the share before."""
        if not self.folds:
            sizes = dict(zip(PARTS, self.shares))
        else:
            sizes = {fold(n): (100 - self.hold) / self.folds for n in range(1, self.folds + 1)} | {"test": self.hold}
        return {part: size for part, size in sizes.items() if size > 0}

    def as_recipe(self) -> dict[str, Any]:
        made: dict[str, Any] = {} if self.way == EACH else {"folds": self.folds} if self.folds else {"shares": list(self.shares)}
        made |= {"hold": self.hold} if self.folds and self.hold and self.way not in (CHOSEN, EACH) else {}
        made |= {"seed": self.seed, "even": list(self.even)}
        return made | ({"way": self.way, "by": self.by} if self.way != CHANCE else {}) | ({"test": list(self.test)} if self.test else {})

    @classmethod
    def from_recipe(cls, said: dict[str, Any]) -> Plan:
        known: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in said.items() if k in cls.__dataclass_fields__}
        return replace(cls(), **known)


@dataclass
class Told:
    """What to say about a division."""

    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    names: dict[str, str] = field(default_factory=dict)  # fold 1 -> Siemens


def give_parts(cases: list[Case], plan: Plan, by: Field | None, library: Library, earlier: dict[str, str] | None = None) -> Told:
    """Fill in the part of every case."""
    if by is None:
        divide(cases, plan.sizes, plan.seed, earlier)
        return Told()
    if earlier:
        raise ValueError("An earlier split can only be kept when the test is made by chance.")
    groups = in_groups(cases)
    said = [values_of(by, members) for members in groups]
    told = {GROUPS: whole_groups, CHOSEN: chosen_ones, LAST: the_last, EACH: each_in_turn}[plan.way](groups, said, plan, by, library)
    unknown = [members for members, values in zip(groups, said) if not values]
    if unknown and not (plan.way == CHOSEN and "not stored" in plan.test):
        where = Counter(m[0].part for m in unknown)
        told.warnings.append(
            f"“{by.title}” is not stored for {plural(len(unknown), 'patient')}: {', '.join(f'{n:,} in {p}' for p, n in sorted(where.items()))}. "
            + ("They may be newer than the test." if plan.way == LAST else "They may belong to a group that is tested.")
        )
    if (several := sum(len(v) > 1 for v in said)) and plan.way in (GROUPS, EACH):
        told.warnings.append(
            f"{plural(several, 'patient has', 'patients have')} more than one value of “{by.title}”. The most common one counts, "
            "so a few images in training may show a group that is tested."
        )
    return told


# ---- by chance


def divide(cases: list[Case], shares: dict[str, float], seed: int = 0, earlier: dict[str, str] | None = None) -> None:
    """Give each group a part. Labels, kinds of images, manufacturers and sexes are spread evenly, and what
    was asked for; the same seed gives the same.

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

    def groups_of(members: list[Case]) -> list[tuple]:
        """What a person counts for: the exact combination, and each thing that was asked for by itself."""
        return [stratum(members), *((number, said) for number, said in enumerate(members[0].spread))]

    total: Counter[str] = Counter()
    inside: dict[tuple, Counter[str]] = defaultdict(Counter)

    def put(members: list[Case], part: str) -> None:
        put_in(members, part)
        total[part] += 1
        for own in groups_of(members):
            inside[own][part] += 1

    free = []
    for members in sorted(groups.values(), key=lambda members: by_seed(members, seed)):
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


def put_in(members: list[Case], part: str) -> None:
    for case in members:
        case.part = part


def by_seed(members: list[Case], seed: int) -> str:
    return hashlib.sha256(f"{seed}:{min(c.key for c in members)}".encode()).hexdigest()


# ---- by something that is known


def whole_groups(groups: list[list[Case]], said: list[list[str]], plan: Plan, by: Field, library: Library) -> Told:
    """Nobody from a hospital that is tested is in training. Of many orders, the one that comes closest to the shares is used."""
    share = {part: size / sum(plan.sizes.values()) for part, size in plan.sizes.items()}
    blocks: dict[tuple, list[list[Case]]] = defaultdict(list)
    for n, (members, values) in enumerate(zip(groups, said)):
        blocks[("", values[0]) if values else ("alone", str(n))].append(members)
    if len(blocks) < len(share):
        raise ValueError(f"“{by.title}” has only {plural(len(blocks), 'group')} here. {len(share)} parts need at least as many.")
    order = sorted(blocks.values(), key=lambda block: min(by_seed(m, plan.seed) for m in block))

    def counts_for(members: list[Case]) -> list[tuple]:
        label = next(filter(None, (c.label for c in members)), "")
        return [("all",), ("label", label), ("kinds", kinds_of(members)), *((n, v) for n, v in enumerate(members[0].spread))]

    kinds = {own: n for n, own in enumerate(dict.fromkeys(own for block in order for m in block for own in counts_for(m)))}
    amount = np.zeros((len(order), len(kinds)))
    for row, block in enumerate(order):
        for members in block:
            for own in counts_for(members):
                amount[row, kinds[own]] += 1
    parts, wanted = list(share), np.outer(list(share.values()), amount.sum(axis=0))
    weight = 1 / amount.sum(axis=0)
    weight[0] *= 2  # the size of the parts counts most
    dice = np.random.default_rng(plan.seed)
    best: tuple[float, list[int]] = float("inf"), []
    for _ in range(min(TRIES, WORK // len(order) + 1)):
        there, where = np.zeros_like(wanted), [0] * len(order)
        for left, row in zip(range(len(order), 0, -1), np.argsort(-amount[:, 0] * dice.uniform(0.3, 1, len(order)))):
            behind = ((wanted - there) * np.minimum(amount[row], 1) * weight).sum(axis=1)
            empty = there[:, 0] == 0
            if left <= empty.sum():
                behind[~empty] = -np.inf
            where[row] = int(np.argmax(behind))
            there[where[row]] += amount[row]
        off = float((((there - wanted) * weight) ** 2).sum())
        if off < best[0]:
            best = off, where
    for block, part in zip(order, best[1]):
        for members in block:
            put_in(members, parts[part])
    return Told([f"Whole groups: everybody with the same “{by.title}” is in one part, so the test shows groups the model has never seen."])


def chosen_ones(groups: list[list[Case]], said: list[list[str]], plan: Plan, by: Field, library: Library) -> Told:
    """Everybody with one of these values is the test, also with other scans. The rest is divided by chance."""
    wanted = [wish(by.fresh(), value, library) for value in plan.test]
    rest = []
    for members, values in zip(groups, said):
        if any(w.takes(values) for w in wanted):
            put_in(members, "test")
        else:
            rest.append(members)
    if len(rest) in (0, len(groups)):
        raise ValueError("Then nobody is left for training." if not rest else "Nobody here is chosen, so there is no test.")
    share_out(rest, plan)
    shown = ", ".join(w.wanted() for w in wanted)
    return Told([f"The test is everybody with {by.title}: {shown}. None of them is in training."])


def the_last(groups: list[list[Case]], said: list[list[str]], plan: Plan, by: Field, library: Library) -> Told:
    """Train on the past, test on the future. Patients with the same date or number are never on both sides."""
    if not by.ranged:
        raise ValueError(f"“{by.title}” holds words, not dates or numbers, so nobody is the last.")
    numbers = [max((n for v in values if (n := by.number(v)) is not None), default=None) for values in said]
    known = sorted({n for n in numbers if n is not None})
    if len(known) < 2:
        raise ValueError(f"“{by.title}” is the same for everybody, or not stored.")
    left, limits = [n for n in numbers if n is not None], {}
    everyone, sizes = len(groups), plan.sizes
    for part in ("test", "validation"):
        if part not in sizes or (part == "validation" and plan.folds):
            continue
        cuts = sorted(set(left))[1:]  # at least one value stays for training
        if not cuts:
            raise ValueError(f"“{by.title}” has too few different values to cut {part} off.")
        aim = sizes[part] / sum(sizes.values()) * everyone
        limits[part] = min(cuts, key=lambda cut: (abs(sum(n >= cut for n in left) - aim), -cut))
        left = [n for n in left if n < limits[part]]
    rest = []
    for members, number in zip(groups, numbers):
        part = next((p for p, cut in limits.items() if number is not None and number >= cut), "")
        put_in(members, part or "train")
        if not part:
            rest.append(members)
    if plan.folds:
        share_out(rest, plan)
    shown = ", ".join(f"{part} from {by.show(cut)}" for part, cut in reversed(limits.items()))
    return Told([f"In the order of “{by.title}”: {shown}. Training has only what comes before."])


def share_out(rest: list[list[Case]], plan: Plan) -> None:
    """Training and validation, or the rounds, of everybody who is not in the test."""
    divide([c for members in rest for c in members], {p: s for p, s in plan.sizes.items() if p != "test"}, plan.seed)


def each_in_turn(groups: list[list[Case]], said: list[list[str]], plan: Plan, by: Field, library: Library) -> Told:
    """As many rounds as there are hospitals: each is the test once."""
    counts = Counter(values[0] if values else UNKNOWN for values in said)
    large = [v for v, n in counts.most_common() if n >= FEWEST_IN_ROUND]
    if len(large) < 2:
        large = [v for v, _ in counts.most_common()]
    small = [v for v in counts if v not in large]
    rounds = len(large) + bool(small)
    if not 2 <= rounds <= MOST_ROUNDS:
        raise ValueError(f"“{by.title}” has {plural(rounds, 'group')} here. Between 2 and {MOST_ROUNDS} can be tested in turn.")
    part_of = {v: fold(n) for n, v in enumerate(large, 1)} | {v: fold(rounds) for v in small}
    for members, values in zip(groups, said):
        put_in(members, part_of[values[0] if values else UNKNOWN])
    names = {fold(n): v for n, v in enumerate(large, 1)} | ({fold(rounds): small[0] if len(small) == 1 else OTHERS} if small else {})
    shown = ", ".join(f"{part} is {name}" for part, name in names.items())
    text = f"{rounds} rounds, one for each “{by.title}”: {shown}. In round 1, test on fold 1 and train on all others, and so on."
    if len(small) > 1:
        text += f" {len(small)} groups with fewer than {FEWEST_IN_ROUND} patients are tested together."
    return Told([text], names=names)


# ---- what to say about it


def remark_on_groups(by: Field, cases: Sequence[Case]) -> list[str]:
    """Which hospital is in which part, unless there are as many values as patients."""
    found: dict[str, Counter[str]] = defaultdict(Counter)
    for members in in_groups(list(cases)):
        found[members[0].part][(values_of(by, members) or [UNKNOWN])[0]] += 1
    if len({v for counts in found.values() for v in counts}) > 5 * MOST_GROUPS:
        return []
    lines = []
    for part in sorted(found, key=lambda p: (p != "test", p)):
        most = found[part].most_common()
        more = f" and {len(most) - 5} more" if len(most) > 5 else ""
        lines.append(f"{part}: {', '.join(f'{v} {n:,}' for v, n in most[:5])}{more}")
    return [f"{by.title} in {'; '.join(lines)}."]


def remark_on_missing(titles: Sequence[str], cases: Sequence[Case]) -> list[str]:
    """A test without a single mutant says nothing about mutants. Happens easily when whole hospitals are the test."""
    tested = [p for p in parts_of(list(cases)) if p not in ("train", "validation")]
    found = []
    for number, title in enumerate(titles):
        values = {c.spread[number] for c in cases} - {UNKNOWN}
        there = {part: {c.spread[number] for c in cases if c.part == part} for part in tested}
        for value in sorted(values) if len(values) <= MOST_GROUPS else ():
            if without := [part for part in tested if value not in there[part]]:
                found.append(f"Nobody in {', '.join(without)} has {title}: {value}. The result there will say nothing about them.")
    return found
