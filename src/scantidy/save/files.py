"""Folders, names and checked copies: what every kind of saving needs."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import unicodedata

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from scantidy.model import Library, Photo, Series
from scantidy.scan import file_digest

BLOCK = 1 << 20


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class Result:
    folder: Path
    saved: int = 0
    held_back: list[tuple[str, str]] = field(default_factory=list)  # source path, reason
    failed: list[tuple[str, str]] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)  # what was done to the images, one sentence each
    left_out: list[str] = field(default_factory=list)  # exact copies of a file that was saved
    notes: list[str] = field(default_factory=list)  # what to know before using the result
    warnings: list[str] = field(default_factory=list)  # those of the notes that can spoil the work
    counts: dict[str, tuple[int, int]] = field(default_factory=dict)  # part -> groups, series
    names: dict[str, str] = field(default_factory=dict)  # part -> what it holds: fold 1 -> Siemens
    stopped: bool = False
    link_table: Path | None = None


def nothing(done: int, total: int) -> None: ...


def never() -> bool:
    return False


def safe_name(value: str, fallback: str) -> str:
    """A folder name that works on every system. If characters had to go, a short code keeps names apart."""
    value = unicodedata.normalize("NFC", value).strip()
    name = re.sub(r'[<>:"/\\|?*^\x00-\x1f]+', " ", value)
    name = re.sub(r"\s+", " ", name).strip(" .")
    if not name:
        return fallback if not value else f"{fallback} {tag(value)}"
    if re.fullmatch(r"(?i)con|prn|aux|nul|com\d|lpt\d", name):
        name += "_"
    if len(name) > 60:
        name = name[:52].rstrip()
        return f"{name} {tag(value)}"
    return name if name == value or "/" not in value and "\\" not in value else f"{name} {tag(value)}"


def tag(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:4]


def new_folder(parent: str | os.PathLike, name: str) -> Path:
    """A folder that does not exist yet. Existing copies are never written into."""
    base = Path(parent) / name
    number, folder = 2, base
    while folder.exists() or folder.with_name(folder.name + " (incomplete)").exists():
        folder, number = base.with_name(f"{name} {number}"), number + 1
    return folder


def check_target(library: Library, parent: str | os.PathLike, needed: int) -> None:
    parent = Path(parent).resolve()
    if not parent.is_dir():
        raise ValueError("Choose a folder that exists.")
    root = Path(library.root).resolve()
    if parent == root or root in parent.parents:
        raise ValueError("Choose a place outside the scanned folder, so that the original stays as it is.")
    free = shutil.disk_usage(parent).free
    if free < needed * 1.05:
        raise ValueError(f"Not enough space there: {needed / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free.")


def exact_copies(series: Iterable[Series], photos: Iterable[Photo]) -> tuple[list[str], list[tuple[Series, str]]]:
    """(files that are equal byte by byte to a saved one, files that only looked equal).

    The scan compares headers and pixel samples. Before a file is left out for good, it is read in full:
    a copy with one flipped bit is not a copy.
    """
    same, different = [], []
    for s in series:
        originals = {i.uid: i.path for i in reversed(s.images)}
        for image in s.copies:
            digest = file_digest(image.path)
            if digest and digest == file_digest(originals[image.uid]):
                same.append(image.path)
            else:
                different.append((s, image.path))
    return same + [p.path for p in photos if any(f.code == "copy" for f in p.findings)], different


def copy_checked(source: str, target: Path) -> tuple[str, int]:
    """Copy, then read the copy back from disk and compare checksums."""
    target.parent.mkdir(parents=True, exist_ok=True)
    digest, size = hashlib.sha256(), 0
    try:
        with open(source, "rb") as src, open(target, "xb") as dst:
            while block := src.read(BLOCK):
                digest.update(block)
                dst.write(block)
                size += len(block)
        shutil.copystat(source, target)
        with open(target, "rb") as written:
            if hashlib.file_digest(written, "sha256").hexdigest() != digest.hexdigest():
                raise ValueError("The copy differs from the original. Check the drive.")
    except (OSError, ValueError):
        target.unlink(missing_ok=True)  # never leave half a file that looks like a whole one
        raise
    return digest.hexdigest(), size


def finish(work: Path, result: Result) -> None:
    """Only a complete copy gets the final name; a stopped one keeps '(incomplete)' in it."""
    if result.stopped:
        result.folder = work
    else:
        work.rename(result.folder)
