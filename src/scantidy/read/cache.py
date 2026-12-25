"""Remember what was read, in the user's private application folder."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3

from contextlib import closing
from pathlib import Path

import platformdirs

from scantidy import __version__
from scantidy.model import Image, Photo, Record, as_dict


def cache_folder() -> Path:
    folder = Path(os.environ.get("SCANTIDY_HOME") or platformdirs.user_data_dir("scantidy", appauthor=False))
    before = folder.with_name("clapeg")  # the name of this program until December 2026
    if not folder.exists() and before.is_dir() and "SCANTIDY_HOME" not in os.environ:
        before.rename(folder)  # the same patients keep the same codes, and no patient names stay behind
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
