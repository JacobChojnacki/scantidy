"""Walk a folder, read every scan and photo in it, and sort them into series.

The folder is only ever read. Results are remembered in a private cache, so scanning the same
folder again reads only new or changed files.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import sqlite3
import time

from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing
from pathlib import Path

import platformdirs

from clapeg import __version__
from clapeg.checks import check_library
from clapeg.config import IGNORED_FILES, IGNORED_FOLDERS
from clapeg.geometry import arrange
from clapeg.model import Image, Library, Photo, Series, as_dict
from clapeg.reader import Record, read_file

Progress = Callable[[int, int], None]
BATCH = 64
WORTH_WORKERS = 1500  # below this, starting processes costs more than it saves


def scan(
    root: str | os.PathLike,
    progress: Progress = lambda done, total: None,
    stop: Callable[[], bool] = lambda: False,
    remember: bool = True,
) -> Library:
    """Read a folder and return everything found in it, checked and sorted."""
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise NotADirectoryError(f"This folder does not exist: {root}")
    started = time.perf_counter()
    library = Library(root)
    files = {}
    for path, size, mtime in walk(root, library.unreadable):
        files[path] = (size, mtime)
        if stop():
            break

    cache = Cache(root) if remember else None
    known = cache.load(files) if cache else {}
    library.reused = len(known)
    records: list[Record] = list(known.values())
    todo = [path for path in files if path not in known]
    fresh: list[tuple[str, Record]] = []
    progress(len(known), len(files))
    for batch in read_all(todo, stop):
        fresh += batch
        progress(len(known) + len(fresh), len(files))
    records += [record for _, record in fresh]
    library.stopped = stop()

    images: list[Image] = []
    for record in records:
        if isinstance(record, Image):
            images.append(record)
        elif isinstance(record, Photo):
            library.photos.append(record)
        elif record:
            library.unreadable.append(tuple(record))
        else:
            library.other_files += 1
    hash_same_size(library.photos, stop)
    if cache:
        cache.save(fresh, files, library.photos, complete=not library.stopped)

    library.series = group(images)
    library.photos.sort(key=lambda p: (p.taken or p.file_date, p.path))
    library.unreadable.sort()
    check_library(library)
    library.seconds = time.perf_counter() - started
    return library


def walk(root: str, problems: list[tuple[str, str]]) -> Iterator[tuple[str, int, int]]:
    folders = [root]
    while folders:
        folder = folders.pop()
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.name in IGNORED_FILES or entry.name.startswith("._"):
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if entry.name not in IGNORED_FOLDERS:
                                folders.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            stat = entry.stat()
                            yield entry.path, stat.st_size, stat.st_mtime_ns
                    except OSError as error:
                        problems.append((entry.path, f"Cannot be opened: {error.strerror or error}"))
        except OSError as error:
            problems.append((folder, f"Folder cannot be opened: {error.strerror or error}"))


def read_batch(paths: list[str]) -> list[tuple[str, Record]]:
    return [(path, read_file(path)) for path in paths]


def read_all(paths: list[str], stop: Callable[[], bool]) -> Iterator[list[tuple[str, Record]]]:
    batches = [paths[i : i + BATCH] for i in range(0, len(paths), BATCH)]
    workers = min((os.cpu_count() or 2), 8)
    if len(paths) >= WORTH_WORKERS and workers > 1:
        try:
            for result in read_in_processes(batches, workers, stop):
                batches.remove([path for path, _ in result])
                yield result
        except (BrokenProcessPool, OSError):
            pass  # no processes available here: the rest is read below
        if stop():
            return
    for batch in batches:
        if stop():
            return
        yield read_batch(batch)


def read_in_processes(batches, workers, stop) -> Iterator[list[tuple[str, Record]]]:
    waiting = iter(list(batches))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        running = {pool.submit(read_batch, batch) for batch, _ in zip(waiting, range(workers * 3))}
        while running:
            done, running = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
                if not stop() and (batch := next(waiting, None)):
                    running.add(pool.submit(read_batch, batch))


def file_digest(path: str) -> str:
    try:
        with open(path, "rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError:
        return ""


def hash_same_size(photos: list[Photo], stop: Callable[[], bool]) -> None:
    """Only files of equal size can be equal, so only those are read in full."""
    by_size = defaultdict(list)
    for photo in photos:
        by_size[photo.size].append(photo)
    todo = [p for same in by_size.values() if len(same) > 1 for p in same if not p.digest]
    with ThreadPoolExecutor(4) as pool:
        for photo, digest in zip(todo, pool.map(lambda p: "" if stop() else file_digest(p.path), todo)):
            photo.digest = digest


def group(images: list[Image]) -> list[Series]:
    """Images with the same series ID form a series; repeated files are set aside as copies."""
    shared: dict[tuple, dict] = {}  # slices of a series have equal tags: keep one dict, not thousands
    members: dict[tuple[str, str], list[Image]] = defaultdict(list)
    for image in images:
        image.tags = shared.setdefault(tuple(image.tags.items()), image.tags)
        # Patient is part of the key: a series ID used for two patients must not mix them.
        members[image.get("SeriesInstanceUID") or os.path.dirname(image.path), image.get("PatientID")].append(image)

    result = []
    for (uid, _), found in members.items():
        found.sort(key=lambda i: i.path)
        seen: dict[str, Image] = {}
        unique, copies = [], []
        for image in found:
            original = seen.get(image.uid) if image.uid else None
            if original and is_copy(original, image):
                copies.append(image)
            else:
                seen.setdefault(image.uid, image)
                unique.append(image)
        series = Series(uid, unique, copies)
        arrange(series)
        result.append(series)
    result.sort(key=lambda s: (s.patient.casefold(), s.get("StudyDate"), series_number(s), s.name.casefold(), s.uid))
    return result


def is_copy(a: Image, b: Image) -> bool:
    """Equal in everything that was read. Files that differ in any of it are kept, and reported."""
    return all(getattr(a, name) == getattr(b, name) for name in ("size", "number", "position", "print_", "damaged", "tags"))


def series_number(series: Series) -> int:
    value = series.get("SeriesNumber")
    return int(value) if value.lstrip("-").isdigit() else 0


def same_pixels(a: Image, b: Image) -> bool:
    """Compare the complete pixels of two files, whatever their headers say."""
    import pydicom

    try:
        one, two = (pydicom.dcmread(i.path, specific_tags=["PixelData"], force=True).get("PixelData") for i in (a, b))
        return one is not None and one == two
    except Exception:
        return False


# ---------------------------------------------------------------- cache


def cache_folder() -> Path:
    folder = Path(os.environ.get("CLAPEG_HOME") or platformdirs.user_data_dir("clapeg", appauthor=False))
    folder.mkdir(parents=True, exist_ok=True)
    try:
        folder.chmod(0o700)  # it holds patient names: only this user may read it
    except OSError:
        pass
    return folder


class Cache:
    """What was read from one folder, kept in the user's private application folder."""

    def __init__(self, root: str) -> None:
        name = hashlib.sha256(os.path.normcase(root).encode()).hexdigest()[:16]
        self.path = cache_folder() / f"{name}.sqlite"

    def open(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        self.path.chmod(0o600)
        if db.execute("PRAGMA user_version").fetchone()[0] != cache_version():
            db.executescript(f"DROP TABLE IF EXISTS files; VACUUM; PRAGMA user_version={cache_version()}")
        db.execute("CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, size INT, mtime INT, kind TEXT, data TEXT)")
        return db

    def load(self, files: dict[str, tuple[int, int]]) -> dict[str, Record]:
        known: dict[str, Record] = {}
        if not self.path.exists():
            return known
        try:
            with closing(self.open()) as db:
                for path, size, mtime, kind, data in db.execute("SELECT * FROM files"):
                    if files.get(path) == (size, mtime):
                        known[path] = unpack(kind, data)
        except (sqlite3.Error, ValueError, TypeError):
            self.forget()  # a damaged cache is only a slower start
            return {}
        return known

    def save(self, fresh, files, photos: list[Photo], complete: bool) -> None:
        try:
            with closing(self.open()) as db, db:
                if complete:
                    gone = [(p,) for (p,) in db.execute("SELECT path FROM files") if p not in files]
                    db.executemany("DELETE FROM files WHERE path=?", gone)
                rows = [(path, *files[path], *pack(record)) for path, record in fresh]
                known = {path for path, _ in fresh}
                rows += [(p.path, *files[p.path], *pack(p)) for p in photos if p.digest and p.path not in known]
                db.executemany("REPLACE INTO files VALUES (?,?,?,?,?)", rows)
        except sqlite3.Error:
            pass

    def forget(self) -> None:
        self.path.unlink(missing_ok=True)


def cache_version() -> int:
    major, minor, patch = (int(n) for n in __version__.split("."))
    return major * 10000 + minor * 100 + patch


def pack(record: Record) -> tuple[str, str]:
    if isinstance(record, (Image, Photo)):
        return type(record).__name__, json.dumps(as_dict(record), ensure_ascii=False)
    return ("broken", json.dumps(record)) if record else ("other", "")


def unpack(kind: str, data: str) -> Record:
    if kind == "other":
        return None
    value = json.loads(data)
    if kind == "Photo":
        return Photo(**value)
    if kind == "Image":
        value["position"] = tuple(value["position"]) if value["position"] else None
        return Image(**value)
    return tuple(value)
