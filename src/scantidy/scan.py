"""Walk a folder, read every scan and photo in it, and sort them into series.

The folder is only ever read. Results are remembered in a private cache, so scanning the same
folder again reads only new or changed files.
"""

from __future__ import annotations

import hashlib
import multiprocessing
import os
import time

from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

from scantidy.check.library import check_library
from scantidy.config import IGNORED_FILES, IGNORED_FOLDERS
from scantidy.decisions import Decisions
from scantidy.model import Image, Library, Photo, Record
from scantidy.read.cache import Cache
from scantidy.read.files import read_file
from scantidy.read.links import link_masks
from scantidy.read.people import link_people
from scantidy.read.series import group
from scantidy.read.tables import read_facts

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
    library.decisions = Decisions(root if remember else "")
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
            library.unreadable.append((record[0], record[1]))
        else:
            library.other_files += 1
    hash_same_size(library.photos, stop)
    if cache:
        cache.save(fresh, files, library.photos, complete=not library.stopped)

    library.series = group(images)
    link_masks(library.series)
    library.photos.sort(key=lambda p: (p.taken or p.file_date, p.path))
    library.unreadable.sort()
    link_people(library, files)
    library.facts = read_facts(library, files)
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
