"""Command line. Without a command, the window opens."""

from __future__ import annotations

import argparse
import sys

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from scantidy import __version__
from scantidy.model import Library, Photo, Series, matches, plural
from scantidy.settings import SETTINGS, how_many, read_choice

if TYPE_CHECKING:
    from scantidy.learn.divide import Plan


def parser() -> argparse.ArgumentParser:
    main = argparse.ArgumentParser(
        prog="scantidy",
        description="See what is in a folder of scans and photos, find what is wrong, and save a clean copy. "
        "The folder itself is never changed.",
        epilog="Start 'scantidy' without a command to open the window.",
    )
    main.add_argument("--version", action="version", version=__version__)
    commands = main.add_subparsers(dest="command", metavar="command")

    def add(name: str, text: str, target: str = "") -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=text, description=text)
        command.add_argument("folder", help="folder, drive or CD to read")
        if target:
            command.add_argument("to", help=target)
        command.add_argument("--find", default="", metavar="WORDS", help='only what contains these words, e.g. "mr brain 2024"')
        words = ", ".join(s.word for s in SETTINGS)
        command.add_argument(
            "--with", dest="settings", action="append", default=[], metavar="SETTING=VALUE",
            help=f"only scans made like this, e.g. --with voltage=120 --with kernel=B30. Settings: {words}; or any DICOM field or column of a table in the folder, "
            "also with a range: EchoTime=80..120, PatientSex=F, IDH=mutant, ContrastBolusAgent=any (or none)",
        )  # fmt: skip
        command.add_argument(
            "--needs",
            action="append",
            default=[],
            metavar="WHAT",
            help="only patients who have this: a kind of image or a column, e.g. --needs flair --needs IDH",
        )
        command.add_argument(
            "--recipe", default="", metavar="FILE", help="choose as in this recipe.json, which a split or the window has written"
        )
        command.add_argument("--all", action="store_true", help="also what you decided to skip")
        command.add_argument("--whole-patients", action="store_true", help="with --with: everything of the patients who have such a scan")
        return command

    add("open", "Open the window with a folder")
    check = add("check", "List all problems. Ends with code 1 when there are any")
    check.add_argument(
        "--images",
        action="store_true",
        help="also look at the images: swapped names, cut off or turned, marked in the wrong place (slower)",
    )
    add("fields", "List the DICOM fields and what tables in the folder say, with examples, to use with --with")
    table = add("table", "Save the metadata as a CSV table", "CSV file to write")
    kind = table.add_mutually_exclusive_group()
    kind.add_argument("--images", action="store_true", help="one row per image instead of one per series")
    kind.add_argument("--patients", action="store_true", help="one row per patient, with all scanner settings that occur")
    kind.add_argument("--photos", action="store_true", help="photos instead of scans")
    kind.add_argument("--structures", action="store_true", help="what is marked in the segmentations, with volumes in ml")
    table.add_argument("--statistics", action="store_true", help="with --images: add min, max, mean and std of the pixels (slower)")
    add("copy", "Save a sorted copy, checked file by file", "folder that will contain the copy")
    share = add("share", "Save a copy without patient details", "folder that will contain the copy")
    share.add_argument("--research", action="store_true", help="keep sex, age, size, weight, series names and shifted dates")
    share.add_argument("--project", default="default", help="give patients other codes than in other projects")
    share.add_argument("--keep-faces", action="store_true", help="do not remove faces from head scans and photos")
    volumes = add(
        "volumes",
        "Save each scan as one file (NIfTI, NRRD, MetaImage, NumPy), with its segmentations",
        "folder that will contain the volumes",
    )
    volumes.add_argument("--project", default="default", help="give patients other codes than in other projects")
    volumes.add_argument("--keep-faces", action="store_true", help="do not remove faces from head scans")
    volumes.add_argument("--format", default="nii.gz", metavar="FORMAT", help="nii.gz (default), nii, nrrd, mha or npz")
    volumes.add_argument("--orientation", default="", metavar="AXES", help="order of the axes, e.g. RAS or LPS; without it, as scanned")
    for command in (share, volumes):
        command.add_argument(
            "--add",
            action="append",
            default=[],
            metavar="COLUMN",
            help="write a column of a table in the folder to patients.csv, e.g. --add IDH",
        )
    split = add(
        "split", "Divide into training, validation and test without leaks, with a dataset card", "folder that will contain the result"
    )
    split.add_argument("--shares", nargs=3, type=float, metavar=("TRAIN", "VAL", "TEST"), help="default: 70 15 15")
    split.add_argument("--photos", action="store_true", help="divide the photos instead of the scans")
    split.add_argument(
        "--patients", default="", metavar="TABLE.CSV", help="who is on which picture: a CSV with the columns file and patient"
    )
    split.add_argument("--keep", default="", metavar="FILES.CSV", help="files.csv of an earlier split: everything in it stays where it was")
    nnunet = add("nnunet", "Write a folder that nnU-Net can plan and train on", "folder that will contain the dataset, usually nnUNet_raw")
    nnunet.add_argument(
        "--image",
        action="append",
        default=[],
        metavar="KIND",
        help="images to use, e.g. --image flair --image t1ce (default: all usual ones)",
    )
    for command in (split, nnunet):
        add_ways(command)
    shortcuts = add("shortcuts", "Can the scanner or the hospital alone tell the answer, such as IDH status? A model would learn that")
    shortcuts.add_argument("--fact", action="append", default=[], metavar="COLUMN", help="what a model should learn, e.g. --fact IDH")
    skip = commands.add_parser("skip", help="Leave patients out of copies, splits and training folders from now on")
    skip.add_argument("folder")
    skip.add_argument("patients", nargs="*", metavar="PATIENT", help="patient IDs; without any, the decisions so far are listed")
    skip.add_argument("--because", default="", metavar="TEXT", help="why; it is written beside every split")
    skip.add_argument("--undo", action="store_true", help="use these patients again")
    compare = add("compare", "Find patients and images that are in two folders, for example in training and test", "the other folder")
    compare.add_argument("--save", default="", metavar="OUT.CSV", help="write the list to this file")
    forget = commands.add_parser("forget", help="Delete what scantidy remembers about a folder")
    forget.add_argument("folder")
    return main


def add_ways(command: argparse.ArgumentParser) -> None:
    """The ways to divide. NAME is a column of a table, a setting of the scanner, “Folder” or any DICOM field."""
    command.add_argument("--seed", type=int, default=0, help="another number gives another split")
    command.add_argument(
        "--even", action="append", default=[], metavar="NAME", help="also spread this evenly, e.g. --even IDH --even PatientAge"
    )
    command.add_argument("--folds", type=int, default=0, metavar="N", help="cross-validation: N equal parts, e.g. --folds 5")
    command.add_argument(
        "--hold", type=float, default=0, metavar="PERCENT", help="with --folds: keep so many patients apart as a final test"
    )
    way = command.add_mutually_exclusive_group()
    way.add_argument(
        "--groups", default="", metavar="NAME", help="never separate equal values, e.g. whole hospitals: --groups InstitutionName"
    )
    way.add_argument(
        "--test",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="these are the test, e.g. --test manufacturer=GE, --test SliceThickness=3..5",
    )
    way.add_argument("--last", default="", metavar="NAME", help="the newest or highest are the test, e.g. --last StudyDate")
    way.add_argument("--each", default="", metavar="NAME", help="one round for each value, e.g. every scanner is the test once")


def read_plan(options: argparse.Namespace, before: dict[str, Any]) -> Plan:
    """What was typed counts more than the recipe."""
    from scantidy.learn.divide import CHOSEN, EACH, GROUPS, LAST, Plan

    plan = Plan.from_recipe(before)
    shares = tuple(getattr(options, "shares", None) or ())
    if options.folds:
        plan = replace(plan, folds=options.folds)
    elif shares:
        plan = replace(plan, shares=shares, folds=0)
    plan = replace(plan, seed=options.seed or plan.seed, even=tuple(options.even) or plan.even, hold=options.hold or plan.hold)
    for way, name in ((GROUPS, options.groups), (LAST, options.last), (EACH, options.each)):
        if name:
            plan = replace(plan, way=way, by=name, test=())
    if options.test:
        asked = [[part.strip() for part in text.partition("=")[::2]] for text in options.test]
        if not all(name and value for name, value in asked):
            raise ValueError("Write --test for example as --test manufacturer=GE.")
        if len({name.casefold() for name, _ in asked}) > 1:
            raise ValueError("--test can be repeated for several values, but only of one field.")
        plan = replace(plan, way=CHOSEN, by=asked[0][0], test=tuple(value for _, value in asked))
    if plan.hold and not plan.folds:
        raise ValueError("--hold needs --folds. Without rounds, the last of the --shares is the test.")
    return plan


def show_progress(done: int, total: int) -> None:
    if sys.stderr.isatty() and (done % 50 == 0 or done >= total):
        print(f"\r{done:,} of {total:,} files", end="\n" if done >= total else "", file=sys.stderr, flush=True)


def summary(library: Library) -> str:
    parts = [plural(len(library.series), "series", "series"), plural(library.image_count, "image")]
    parts += [plural(library.patient_count, "patient"), plural(len(library.photos), "photo")]
    if library.unreadable:
        parts.append(plural(len(library.unreadable), "unreadable file"))
    return ", ".join(parts)


def label(series: Series) -> str:
    return " / ".join(filter(None, (series.patient or "no patient ID", series.date, series.modality, series.name)))


def main(arguments: list[str] | None = None) -> int:
    options = parser().parse_args(arguments)
    if options.command in (None, "open"):
        from scantidy.gui.app import run

        return run(getattr(options, "folder", ""))
    try:
        return command_line(options)
    except (OSError, ValueError) as error:
        print(f"scantidy: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


def command_line(options: argparse.Namespace) -> int:
    from scantidy.decisions import Decisions
    from scantidy.read.cache import Cache
    from scantidy.save.private import save_without_details
    from scantidy.save.sorted import save_sorted
    from scantidy.save.volumes import save_volumes
    from scantidy.scan import scan

    if options.command == "forget":
        import os

        Cache(os.path.abspath(options.folder)).forget()
        Decisions(os.path.abspath(options.folder)).forget()
        return 0

    library = scan(options.folder, show_progress)
    print(summary(library))
    if options.command == "skip":
        return decide(options, library)
    series, photos, recipe = select(options, library)

    if options.command == "shortcuts":
        return list_shortcuts(options, library, series)

    if options.command == "check":
        if options.images:
            from scantidy.learn.odd import look_closer

            for one, finding in look_closer(library, show_progress):
                one.findings.append(finding)
        found = [(label(s), f) for s in series for f in s.findings] + [(p.path, f) for p in photos for f in p.findings]
        for name, finding in found:
            print(f"{finding.level:8}{name}: {finding.text}")
        for path, reason in library.unreadable:
            print(f"problem {path}: {reason}")
        return int(any(f.level == "problem" for _, f in found) or bool(library.unreadable))

    if options.command == "fields":
        return list_fields(library)

    if options.command == "table":
        return write_table(options, library, series, photos)

    if options.command == "split":
        return write_split(options, library, series, photos, recipe)

    if options.command == "compare":
        library.series, library.photos = series, photos
        return compare_folders(options, library)

    if options.command == "nnunet":
        from scantidy.save.nnunet import save_nnunet

        result = save_nnunet(library, series, photos, options.to, options.image, read_plan(options, {}), show_progress)
    elif options.command == "copy":
        result = save_sorted(library, series, photos, options.to, show_progress)
    else:
        from scantidy.clean.header import Options

        volumes = options.command == "volumes"
        chosen = Options(volumes or options.research, options.project, not options.keep_faces, tuple(options.add))
        what = (library, series, photos, options.to, chosen, show_progress)
        result = save_volumes(*what, ending=options.format, orientation=options.orientation) if volumes else save_without_details(*what)
    print(f"{plural(result.saved, 'file')} saved in {result.folder}")
    for text in result.changed:
        print(text)
    if result.left_out:
        print(f"{plural(len(result.left_out), 'exact copy', 'exact copies')} left out")
    for title, files in (("Held back", result.held_back), ("Failed", result.failed)):
        for path, reason in files:
            print(f"{title}: {path}: {reason}")
    if result.link_table:
        print(f"Which code belongs to which patient (keep this private): {result.link_table}")
    return int(bool(result.failed))


def decide(options: argparse.Namespace, library: Library) -> int:
    from scantidy.decisions import PATIENT

    names = {i.casefold(): library.person(s) for s in library.items for i in (s.patient, library.person(s)) if i}
    names |= {i.casefold(): person for ids in library.ids_of_people().values() for person in ids[:1] for i in ids}
    if unknown := [p for p in options.patients if p.casefold() not in names]:
        raise ValueError(f"Nobody here is called {', '.join(unknown)}.")
    for patient in options.patients:
        library.decisions.decide((PATIENT, names[patient.casefold()]), None if options.undo else True, options.because)
    for made in library.decisions.made.values():
        print(f"{'skip' if made.skip else 'keep'}  {made.id}" + (f": {made.because}" if made.because else ""))
    return 0


def list_shortcuts(options: argparse.Namespace, library: Library, series: list[Series]) -> int:
    from scantidy.fields import find_fact
    from scantidy.learn.shortcuts import find_shortcuts
    from scantidy.read.tables import main_facts

    facts = [f for name in options.fact if (f := find_fact(name, library))] if options.fact else main_facts(library)
    if not facts or len(facts) < len(options.fact):
        there = ", ".join(f.title for f in library.facts if f.spreads)
        raise ValueError(f"No table in the folder says this about the patients. There is: {there or 'nothing'}.")
    found = find_shortcuts(library, series, facts, show_progress)
    for one in found:
        print(f"note: {one.text()}")
    if not found:
        print(f"Nothing here tells {' or '.join(f.title for f in facts)} without the images.")
    return int(bool(found))


def select(options: argparse.Namespace, library: Library) -> tuple[list[Series], list[Photo], dict[str, Any]]:
    """What the options leave, and the recipe that leaves the same."""
    from scantidy.decisions import kept, say_skipped
    from scantidy.recipe import read_recipe, write_recipe

    words = options.find
    choice = read_choice(options.settings, library.series, library, options.whole_patients)
    before: dict[str, Any] = {}
    if options.recipe:
        written, before, notes = read_recipe(options.recipe, library)
        words = words or str(before.get("words", ""))
        choice.fields += written.fields
        choice.needs |= written.needs
        choice.whole |= written.whole
        for setting, values in written.wanted.items():
            choice.wanted.setdefault(setting, values)
        for note in notes:
            print(f"note: {note}")
    if options.all:
        library.decisions.made = {}  # for this run only; what was decided stays on the disk
    choice.needs |= set(options.needs)
    series = [s for s in library.series if matches(s.search_text(), words)]
    photos = [p for p in library.photos if matches(p.search_text(), words)]
    before_skipping = [*series, *photos]
    if options.command not in ("check", "compare"):
        series, photos = kept(library, series), kept(library, photos)
        if told := say_skipped(library, before_skipping):
            print(f"note: {told}, as you decided. --all uses everything.")
    if choice:
        series, photos = choice.pick(series, library), []
        print(f"Chosen: {plural(how_many(series, library), 'patient')}, {plural(len(series), 'series', 'series')}")
    return series, photos, write_recipe(library, choice, words) | {"split": before.get("split", {})}


def write_split(options: argparse.Namespace, library: Library, series: list[Series], photos: list[Photo], recipe: dict[str, Any]) -> int:
    from scantidy.learn.split import save_split

    plan = read_plan(options, recipe["split"])
    result = save_split(library, series, photos, options.to, plan, options.keep, options.photos, options.patients, recipe, show_progress)
    for part, (groups, count) in result.counts.items():
        name = f", {result.names[part]}" if part in result.names else ""
        print(f"{part:11}{plural(groups, 'group'):>14}{count:>9,} series or pictures{name}")
    for note in result.notes:
        print(f"note: {note}")
    print(f"Saved in {result.folder}")
    return 0


def compare_folders(options: argparse.Namespace, library: Library) -> int:
    from scantidy.learn.compare import compare

    shared = compare(library, options.to, show_progress)
    print(
        f"{shared.headline}. The first folder has {plural(shared.people[0], 'patient')}, the second {plural(shared.people[1], 'patient')}."
    )
    for one in shared.found[:20]:
        print(f"{one.first or '?':24}{one.second or '?':24}{', '.join(one.why)}")
    if len(shared.found) > 20:
        print(f"and {len(shared.found) - 20:,} more. Write them all to a file with --save.")
    for note in shared.notes:
        print(f"note: {note}")
    if options.save:
        shared.save(options.save)
        print(f"Saved {options.save}")
    return int(bool(shared.found))


def list_fields(library: Library) -> int:
    from pydicom.datadict import keyword_for_tag

    from scantidy.fields import everything_here, examples

    for found, values in everything_here(library, show_progress):
        name = found.tag if isinstance(found.tag, str) else keyword_for_tag(found.tag)
        print(f"{name:36}{examples(values, 6)}")
    return 0


def write_table(options: argparse.Namespace, library: Library, series: list[Series], photos: list[Photo]) -> int:
    from scantidy.save.tables import save_image_table, save_patient_table, save_photo_table, save_series_table, save_structure_table

    if options.photos:
        save_photo_table(photos, options.to)
    elif options.patients:
        save_patient_table(library, series, options.to)
    elif options.structures:
        save_structure_table(series, options.to)
    elif options.images or options.statistics:
        save_image_table(series, options.to, options.statistics, show_progress)
    else:
        save_series_table(series, options.to)
    print(f"Saved {options.to}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
