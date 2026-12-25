"""Keep or skip: what a person decided is remembered, respected everywhere, and written down."""

import csv
import json

import numpy as np
import pytest

from test_training import heads, study  # noqa: F401  (a fixture)

from scantidy.decisions import PATIENT, SCAN, Decisions, all_files, kept
from scantidy.learn.marks import check_marks, compare, find_mirrored
from scantidy.learn.shortcuts import compare as tells
from scantidy.learn.shortcuts import find_shortcuts, parts_of_ids
from scantidy.learn.split import save_split
from scantidy.main import main
from scantidy.read.nifti import make_nifti
from scantidy.recipe import read_recipe, save_recipe, write_recipe
from scantidy.save.nnunet import save_nnunet
from scantidy.scan import scan
from scantidy.settings import Choice


def rows_of(path):
    with open(path, encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def test_a_decision_is_remembered_and_can_be_taken_back(study):  # noqa: F811
    library = study(6)
    library.decisions.decide((PATIENT, "case_002"), True, " moved  a lot ")
    again = scan(study.folder)
    assert [d.because for d in again.decisions.skipped] == ["moved a lot"]
    assert {s.patient for s in library.series} - {s.patient for s in kept(again, again.series)} == {"case_002"}
    assert not list(study.folder.rglob("*decision*"))  # nothing is written into the scanned folder
    again.decisions.decide((PATIENT, "CASE_002"), None)
    assert not scan(study.folder).decisions and not all_files()


def test_one_scan_can_be_skipped_and_its_segmentation_goes_with_it(study):  # noqa: F811
    library = study(4)
    flair = next(s for s in library.series if s.patient == "case_001" and s.name == "flair")
    mask = next(s for s in library.series if s.patient == "case_001" and s.is_mask)
    assert mask.scan is not None
    subject = library.decisions.subject(library, mask.scan, whole_patient=False)
    assert subject[0] == SCAN and subject[1].startswith("case_001/")
    library.decisions.decide(subject, True)
    left = kept(library, library.series)
    assert mask not in left and mask.scan not in left and len(left) == 14 and flair is not None


def test_a_damaged_file_is_put_aside(study):  # noqa: F811
    study(3).decisions.decide((PATIENT, "case_000"), True)
    all_files()[0].write_text("{")
    assert not Decisions(str(study.folder)) and not all_files()


def test_splits_and_nnunet_leave_them_out_and_say_why(study, tmp_path, capsys):  # noqa: F811
    study(12)
    assert main(["skip", str(study.folder), "case_003", "--because", "T1 and T2 swapped"]) == 0
    assert main(["skip", str(study.folder), "nobody"]) == 2
    assert main(["split", str(study.folder), str(tmp_path)]) == 0
    assert "1 patient skipped, as you decided" in capsys.readouterr().out
    split = next(tmp_path.glob("scantidy split*"))
    assert "case_003" not in (split / "split.csv").read_text(encoding="utf-8")
    assert [(r["id"], r["because"]) for r in rows_of(split / "skipped.csv")] == [("case_003", "T1 and T2 swapped")]
    assert "case_003" not in (split / "dataset card.md").read_text(encoding="utf-8")

    library = scan(study.folder)
    made = save_nnunet(library, kept(library, library.series), [], tmp_path)
    assert (made.folder / "skipped.csv").exists() and not list(made.folder.rglob("case_003*"))

    (tmp_path / "all").mkdir()
    assert main(["split", str(study.folder), str(tmp_path / "all"), "--all"]) == 0
    whole = next((tmp_path / "all").glob("*"))
    assert "case_003" in (whole / "split.csv").read_text(encoding="utf-8") and not (whole / "skipped.csv").exists()
    assert json.loads((whole / "recipe.json").read_text(encoding="utf-8"))["skipped"] == []


def test_a_copy_without_patient_details_does_not_name_who_was_skipped(study, tmp_path):  # noqa: F811
    study(6).decisions.decide((PATIENT, "case_004"), True, "asked not to take part")
    assert main(["volumes", str(study.folder), str(tmp_path), "--keep-faces"]) == 0
    copy = next(p for p in tmp_path.iterdir() if "scantidy" in p.name)
    assert not list(copy.rglob("skipped*"))
    assert all("case_004" not in p.read_text(encoding="utf-8-sig") for p in copy.rglob("*.csv"))


def test_a_recipe_takes_the_decisions_along(study, tmp_path, monkeypatch):  # noqa: F811
    library = study(6)
    library.decisions.decide((PATIENT, "case_001"), True, "cut off")
    recipe = write_recipe(library, Choice())
    assert recipe["found"]["patients"] == 5
    save_recipe(recipe, tmp_path / "r.json")
    monkeypatch.setenv("SCANTIDY_HOME", str(tmp_path / "another computer"))
    there = scan(study.folder)
    _, _, notes = read_recipe(tmp_path / "r.json", there)
    assert there.decisions.skipped[0].because == "cut off" and len(notes) == 1 and "skips 1 patient" in notes[0]


def test_forget_deletes_decisions(study):  # noqa: F811
    study(3).decisions.decide((PATIENT, "case_000"), False)
    assert main(["forget", str(study.folder)]) == 0 and not all_files()


# ---- segmentations in the wrong place


def tumours(mirrored=(), moved=()):
    """A bright spot on the left, and a segmentation of it. Returns (voxels, marked)."""

    def make(i):
        rng = np.random.default_rng(i)
        x, y, z = np.mgrid[-1:1:40j, -1:1:40j, -1:1:12j]
        head = (x**2 + y**2 + z**2) < 0.8
        marked = ((x - 0.4) ** 2 + (y - rng.uniform(-0.2, 0.2)) ** 2 + z**2) < 0.05
        voxels = np.where(head, rng.normal(400, 40, x.shape), 0) + marked * 500
        if i in mirrored:
            marked = marked[::-1]
        if i in moved:
            marked = np.roll(marked, 14, axis=1)
        return voxels.clip(0).astype(np.int16), marked

    return make


def test_marked_in_the_background_or_on_the_wrong_side(tmp_path):
    make = tumours(mirrored={5}, moved={8})
    for i in range(24):
        voxels, marked = make(i)
        folder = tmp_path / f"in/case_{i:03d}"
        folder.mkdir(parents=True)
        (folder / f"case_{i:03d}_flair.nii").write_bytes(make_nifti(voxels, np.eye(4)))
        (folder / f"case_{i:03d}_seg.nii").write_bytes(make_nifti(marked.astype(np.uint8), np.eye(4)))
    found = {(s.patient, f.code) for s, f in check_marks(scan(tmp_path / "in"))}
    assert ("case_005", "mirrored") in found and ("case_008", "mark-outside") in found
    assert {p for p, _ in found} == {"case_005", "case_008"}


def test_no_clear_background_says_nothing():
    voxels = np.random.default_rng(0).integers(1, 900, (20, 20, 9))
    place = compare(voxels, voxels > 800, np.eye(4))
    assert place is not None and place.outside is None and place.apart is None


def test_a_few_patients_have_no_usual_side():
    assert find_mirrored({i: {"flair": 1.0 if i else -1.0} for i in range(8)}) == []
    assert find_mirrored({i: {"flair": 1.0 if i else -1.0} for i in range(30)}) == [0]
    assert find_mirrored({i: {"flair": 1.0 if i else -1.0, "t2": 2.0} for i in range(30)}) == []  # one image speaks against it


# ---- what tells the answer without the images


def test_a_hospital_that_tells_the_answer(study, tmp_path):  # noqa: F811
    study(40)
    rows = "".join(f"case_{i:03d},{'mutant' if i % 2 else 'wildtype'},{'Rome' if i % 2 or i < 6 else 'Paris'}\n" for i in range(40))
    (study.folder / "patients.csv").write_text("patient,IDH,Hospital\n" + rows)
    library = scan(study.folder)
    (found,) = find_shortcuts(library, library.series, [f for f in library.facts if f.title == "IDH"])
    assert found.by == "Hospital" and found.right > 0.9 and "Paris: 17 of 17 wildtype" in found.text()
    assert main(["shortcuts", str(study.folder), "--fact", "IDH"]) == 1
    result = save_split(library, library.series, [], tmp_path)
    assert any("Hospital alone tells IDH right" in n for n in result.notes)
    assert "Hospital alone tells IDH right" in (result.folder / "dataset card.md").read_text(encoding="utf-8")


def test_chance_does_not_warn():
    rng = np.random.default_rng(1)
    tables = [{str(i): (str(rng.integers(6)), "ab"[int(rng.integers(2))]) for i in range(80)} for _ in range(60)]
    assert sum(tells(t, 0.002) is not None for t in tables) <= 1


def test_the_hospital_in_patient_ids():
    ids = {f"tcga-{site}-{i:04d}": [f"tcga-{site}-{i:04d}"] for i, site in enumerate(["du", "06", "hg"] * 8)}
    found = parts_of_ids(ids)
    assert list(found) == ["Part 2 of the patient ID (TCGA-06-…)"] or list(found)[0].startswith("Part 2 of the patient ID (TCGA-")
    assert parts_of_ids({f"case_{i}": [f"case_{i}"] for i in range(30)}) == {}


@pytest.mark.parametrize("swap", [{4}])
def test_look_closer_does_both(study, swap, capsys):  # noqa: F811
    study(24, images=heads(swap=swap))
    assert main(["check", str(study.folder), "--images"]) in (0, 1) and "looks like a t2" in capsys.readouterr().out
