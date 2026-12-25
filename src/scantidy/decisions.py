"""What a person decided about a patient or scan after looking at it: keep it, or skip it and why.

Decisions are the user's own work. They lie in the private application folder, beside what was read, and never in the scanned
folder. They survive a new version, and go only when the user forgets a folder.
"""

from __future__ import annotations

import hashlib
import json
import os

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, TypeVar

from scantidy.model import Library, Photo, Series, plural
from scantidy.read.cache import cache_folder

PATIENT, SCAN, PHOTO = "patient", "scan", "photo"
ENDING = ".decisions.json"
HEAD = ["what", "id", "decision", "because", "date"]
Item = TypeVar("Item", bound="Series | Photo")


@dataclass(frozen=True)
class Decision:
    what: str  # patient, scan or photo
    id: str  # patient ID, or the place of the file in the folder
    skip: bool
    because: str = ""
    date: str = ""

    @property
    def key(self) -> tuple[str, str]:
        return self.what, self.id.casefold()

    def row(self) -> list[str]:
        return [self.what, self.id, "skip" if self.skip else "keep", self.because, self.date]


class Decisions:
    """All decisions about one folder. Every change is saved at once."""

    def __init__(self, root: str = "") -> None:
        self.root = root
        self.made: dict[tuple[str, str], Decision] = {}
        name = hashlib.sha256(os.path.normcase(root).encode()).hexdigest()[:16]
        self.path = cache_folder() / f"{name}{ENDING}" if root else None
        if self.path and self.path.exists():
            try:
                rows = json.loads(self.path.read_text(encoding="utf-8"))["decisions"]
                self.made = {d.key: d for d in (Decision(**row) for row in rows)}
            except (OSError, ValueError, KeyError, TypeError):
                self.path.replace(self.path.with_suffix(".damaged"))  # somebody's work: put aside, not thrown away

    def __bool__(self) -> bool:
        return bool(self.made)

    def of(self, library: Library, item: Series | Photo) -> Decision | None:
        """What was decided about the patient counts for all their images; a segmentation goes with its scan."""
        if (person := library.person(item)) and (made := self.made.get((PATIENT, person.casefold()))):
            return made
        if all(what == PATIENT for what, _ in self.made):
            return None  # nothing is known about single files, so their places need not be worked out
        if isinstance(item, Photo):
            return self.made.get((PHOTO, self.place(item.path)))
        own = self.made.get((SCAN, self.place(item.first.path)))
        return own or (self.made.get((SCAN, self.place(item.scan.first.path))) if item.scan else None)

    def skips(self, library: Library, item: Series | Photo) -> bool:
        made = self.of(library, item)
        return made is not None and made.skip

    def place(self, path: str) -> str:
        return os.path.relpath(path, self.root).replace(os.sep, "/").casefold()

    def subject(self, library: Library, item: Series | Photo, whole_patient: bool = True) -> tuple[str, str]:
        """What a decision about this item is about: the patient if there is one, otherwise the file."""
        if whole_patient and (person := library.person(item)):
            return PATIENT, person
        path = item.path if isinstance(item, Photo) else item.first.path
        return PHOTO if isinstance(item, Photo) else SCAN, os.path.relpath(path, self.root).replace(os.sep, "/")

    def decide(self, subject: tuple[str, str], skip: bool | None, because: str = "") -> None:
        """`None` takes a decision back."""
        key = subject[0], subject[1].casefold()
        self.made.pop(key, None)
        if skip is not None:
            self.made[key] = Decision(*subject, skip, " ".join(because.split()), str(date.today()))
        self.save()

    def add(self, others: Iterable[Decision]) -> int:
        """Decisions from a recipe. What was decided here stays. Returns how many were new."""
        new = {d.key: d for d in others if d.key not in self.made}
        self.made |= new
        return len(new)

    def save(self) -> None:
        if not self.path:
            return
        if not self.made:
            self.path.unlink(missing_ok=True)
            return
        fresh = self.path.with_suffix(".new")
        text = json.dumps({"folder": self.root, "decisions": [asdict(d) for d in self.made.values()]}, indent=1, ensure_ascii=False)
        fresh.touch(mode=0o600)
        fresh.write_text(text, encoding="utf-8")
        fresh.replace(self.path)  # never half a file

    def forget(self) -> None:
        self.made = {}
        if self.path:
            self.path.unlink(missing_ok=True)

    @property
    def skipped(self) -> list[Decision]:
        return sorted((d for d in self.made.values() if d.skip), key=lambda d: (d.what, d.id.casefold()))


def kept(library: Library, items: Iterable[Item]) -> list[Item]:
    """Without what somebody decided to skip."""
    return [i for i in items if not library.decisions.skips(library, i)] if library.decisions else list(items)


def write_skipped(library: Library, used: Iterable[Any], folder: Path) -> str:
    """Who was left out of this split or dataset, and why: what a paper has to report. Returns a sentence, or "" if nobody was."""
    from scantidy.save.tables import write_csv

    there = {d.key for i in used if (d := library.decisions.of(library, i))}
    rows = [d for d in library.decisions.skipped if d.key not in there]
    if not rows:
        return ""
    write_csv(folder / "skipped.csv", HEAD, (d.row() for d in rows))
    return f"{plural(len(rows), 'patient or scan was', 'patients or scans were')} skipped, as you decided. skipped.csv says why."


def say_skipped(library: Library, items: Iterable[Any]) -> str:
    """ "2 patients skipped", counted among these items."""
    made = {d.key: d for i in items if (d := library.decisions.of(library, i)) and d.skip}
    counts = [(sum(d.what == what for d in made.values()), what) for what in (PATIENT, SCAN, PHOTO)]
    parts = [plural(n, what) for n, what in counts if n]
    return f"{' and '.join(parts)} skipped" if parts else ""


def all_files() -> list[Path]:
    return sorted(cache_folder().glob(f"*{ENDING}"))
