"""The sorted copy."""

from __future__ import annotations

import os

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from scantidy import __version__
from scantidy.model import Library, Photo, Series
from scantidy.read.volumes import data_file
from scantidy.save.files import (
    Result,
    check_target,
    copy_checked,
    exact_copies,
    finish,
    never,
    new_folder,
    nothing,
    now_utc,
    safe_name,
    tag,
)
from scantidy.save.tables import write_csv
from scantidy.scan import Progress


def plan_sorted(series: Iterable[Series], photos: Iterable[Photo]) -> list[tuple[str, str]]:
    """(source, path inside the copy) for every file. Copies of the same image are left out."""
    plan, taken = [], set()

    def add(source: str, folder: str, name: str, suffix: str) -> None:
        target, number = f"{folder}/{name}{suffix}", 2
        while target.casefold() in taken:  # macOS and Windows ignore case in names
            target, number = f"{folder}/{name} ({number}){suffix}", number + 1
        taken.add(target.casefold())
        plan.append((source, target))

    folders: dict[str, str] = {}
    for s in series:
        study = f"{s.date or 'No date'} {s.get('StudyDescription')}".strip()
        number = s.get("SeriesNumber")
        path = "/".join(
            (
                "Scans",
                safe_name(s.modality, "Unknown type"),
                safe_name(s.patient, "No patient ID"),
                safe_name(study, "Study"),
                safe_name(f"{int(number):03d} {s.name}" if number.isdigit() else s.name, "Series"),
            )
        )
        # Two different series can have equal names: keep them in separate folders.
        folder, count = path, 2
        while folders.setdefault(folder.casefold(), s.uid) != s.uid:
            folder, count = f"{path} ({count})", count + 1
        if s.is_volume:
            name = os.path.basename(s.first.path)
            if data := data_file(s.first.path):  # the header names its data file, so both keep their names in a folder of their own
                place = (
                    f"Scans/{s.modality}/{safe_name(s.patient, 'No patient')}/{safe_name(os.path.splitext(name)[0], 'volume')} {tag(s.uid)}"
                )
                for part in (s.first.path, data):
                    add(part, place, *os.path.splitext(os.path.basename(part)))
                continue
            suffix = ".nii.gz" if name.lower().endswith(".nii.gz") else os.path.splitext(name)[1]
            add(
                s.first.path,
                "/".join((f"Scans/{s.modality}", safe_name(s.patient, "No patient"))),
                safe_name(name[: -len(suffix)], "volume"),
                suffix,
            )
            continue
        if s.modality == "Slide":
            name, suffix = os.path.splitext(os.path.basename(s.first.path))
            add(s.first.path, "/".join(("Slides", safe_name(s.patient, "No patient"))), safe_name(name, "slide"), suffix.lower())
            continue
        digits = max(4, len(str(len(s.images))))
        for index, image in enumerate(s.images, 1):
            add(image.path, folder, f"{index:0{digits}d}", ".dcm")
    for p in photos:
        if any(f.code == "copy" for f in p.findings):
            continue
        folder = f"Photos/{p.taken[:4]}/{p.taken[:7]}" if p.taken else "Photos/No date"
        name, suffix = os.path.splitext(os.path.basename(p.path))
        add(p.path, folder, safe_name(name, "photo"), suffix.lower())
    return plan


def save_sorted(
    library: Library, series: list[Series], photos: list[Photo], parent: str | os.PathLike, progress: Progress = nothing,
    stop: Callable[[], bool] = never,
) -> Result:  # fmt: skip
    plan = plan_sorted(series, photos)
    check_target(library, parent, sum(s.size for s in series) + sum(p.size for p in photos))
    result = Result(new_folder(parent, f"scantidy copy {date.today()}"))
    result.left_out, different = exact_copies(series, photos)
    folders = {source: target.rsplit("/", 1)[0] for source, target in plan}
    for number, (s, path) in enumerate(different, 1):
        plan.append((path, f"{folders[s.first.path]}/differs {number:04d}.dcm"))
    work = result.folder.with_name(result.folder.name + " (incomplete)")
    work.mkdir()

    def one(item: tuple[str, str]) -> tuple[str, str, str, int, str]:
        source, target = item
        if stop():
            return source, target, "", 0, ""
        try:
            digest, size = copy_checked(source, work / target)
            return source, target, digest, size, ""
        except (OSError, ValueError) as error:
            return source, target, "", 0, getattr(error, "strerror", None) or str(error)

    rows = []
    with ThreadPoolExecutor(4) as pool:
        for done, (source, target, digest, size, error) in enumerate(pool.map(one, plan), 1):
            if error:
                result.failed.append((source, error))
            elif digest:
                rows.append((target, digest, size, source))
                result.saved += 1
            progress(done, len(plan))
    result.stopped = stop() and result.saved < len(plan)
    header = [f"scantidy {__version__}", f"copied {now_utc()}", f"from {library.root}"]
    write_csv(work / "files.csv", ["file", "sha256", "bytes", "original"], rows, header)
    if result.left_out:
        write_csv(work / "left out.csv", ["exact copy, not saved again"], [[path] for path in result.left_out])
    finish(work, result)
    return result
