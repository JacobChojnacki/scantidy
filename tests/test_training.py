"""Patients and what they have, recipes, folders for nnU-Net, and images that do not fit their name."""

import csv
import json

from pathlib import Path

import numpy as np
import pytest

from pictures import texture

from scantidy.fields import Fact, find_fact
from scantidy.learn.odd import check_images
from scantidy.learn.split import save_split
from scantidy.main import main
from scantidy.people import holdings, is_dataset, main_columns, who_has
from scantidy.read.labels import structures_of
from scantidy.read.nifti import make_nifti
from scantidy.read.volumes import load_volume
from scantidy.recipe import read_recipe, save_recipe, write_recipe
from scantidy.save.nnunet import cases_of, save_nnunet, usual_images
from scantidy.scan import scan
from scantidy.settings import SETTINGS, Choice, how_many

SEQUENCES = ("flair", "t1", "t2")
SHAPE = (16, 18, 10)


@pytest.fixture
def study(tmp_path):
    """study(8, without={(3, "t2")}) writes patients with three sequences, a segmentation with the labels 1 and 4, and a table."""
    folder = tmp_path / "glioma"

    def make(patients=8, without=(), images=None):
        rng = np.random.default_rng(0)
        for i in range(patients):
            name = f"case_{i:03d}"
            (folder / name).mkdir(parents=True)
            for sequence in SEQUENCES:
                if (i, sequence) not in without:
                    voxels = images(i, sequence) if images else rng.integers(1, 900, SHAPE).astype(np.int16)
                    (folder / name / f"{name}_{sequence}.nii").write_bytes(make_nifti(voxels, np.eye(4)))
            if (i, "seg") not in without:
                mask = np.zeros(images(i, "t1").shape if images else SHAPE, np.uint8)
                mask[3:6, 3:6, 2:5], mask[8:10, 8:10, 5:7] = 1, 4
                (folder / name / f"{name}_seg.nii").write_bytes(make_nifti(mask, np.eye(4)))
        rows = "".join(f"case_{i:03d},{'mutant' if i % 2 else 'wildtype'},{30 + i}\n" for i in range(patients) if i != 1)
        (folder / "patients.csv").write_text("patient,IDH,Age\n" + rows)
        return scan(folder)

    make.folder = folder
    return make


# ---- who has what


def test_every_patient_with_what_is_there_and_what_is_missing(study):
    library = study(8, without={(3, "t2"), (5, "seg")})
    has = holdings(library)
    assert has.columns == ["flair", "t1", "t2", "seg"] == main_columns(library, 4) and main_columns(library, 2) == ["flair", "t1"]
    assert is_dataset(library)
    assert "t2" not in has.of["case_003"] and set(has.of["case_005"]) == {"flair", "t1", "t2"}
    assert who_has(library, ["T2", "seg"]) == {f"case_{i:03d}" for i in (0, 1, 2, 4, 6, 7)}
    assert who_has(library, ["t2", "IDH"]) == {f"case_{i:03d}" for i in (0, 2, 4, 5, 6, 7)}  # nobody knows the IDH of case 1
    with pytest.raises(ValueError, match="Nobody here has “pet”. There is: flair, t1, t2, seg, IDH"):
        who_has(library, ["pet"])


def test_descriptions_that_everyone_writes_differently_are_one_kind(make_scan):
    for i in range(6):
        make_scan(f"{i}/ct", series=f"1.{i}", StudyInstanceUID=f"2.{i}", PatientID=f"P{i}", SeriesDescription=f"Protocol of doctor {i}")
        make_scan(f"{i}/mr", series=f"3.{i}", StudyInstanceUID=f"2.{i}", PatientID=f"P{i}", SeriesDescription="AX T2", Modality="MR")
    assert set(holdings(scan(make_scan.folder)).columns) == {"CT", "AX T2"}


# ---- recipes


def test_a_recipe_finds_the_same_patients_again(study, tmp_path):
    library = study(8, without={(3, "t2")})
    idh = find_fact("IDH", library)
    assert isinstance(idh, Fact)
    idh = idh.fresh()
    idh.values = {"mutant"}
    choice = Choice(fields=[idh], needs={"t2"}, whole=True)
    recipe = write_recipe(library, choice, "glioma")
    assert recipe["found"] == {"patients": 2, "series": 8} and recipe["words"] == "glioma"  # 5 and 7: mutant, and with a T2

    path = tmp_path / "recipe.json"
    save_recipe(recipe, path)
    again, read, notes = read_recipe(path, library)
    assert not notes and read["has all of"] == ["t2"] and again.whole
    assert [s.uid for s in again.pick(library.series, library)] == [s.uid for s in choice.pick(library.series, library)]


def test_a_recipe_says_what_is_different_now(make_scan, tmp_path):
    voltage = next(s for s in SETTINGS if s.word == "voltage")
    for i, kv in enumerate((80, 100, 100)):
        make_scan(f"{i}", series=f"1.{i}", StudyInstanceUID=f"2.{i}", PatientID=f"P{i}", KVP=kv)
    library = scan(make_scan.folder)
    save_recipe(write_recipe(library, Choice({voltage: {"80 kv", "100 kv"}})), tmp_path / "r.json")
    (make_scan.folder / "0").unlink()
    choice, _, notes = read_recipe(tmp_path / "r.json", now := scan(make_scan.folder))
    assert how_many(choice.pick(now.series, now), now) == 2
    assert any("80 kv does not occur" in n for n in notes) and any("written for 3 patients. In this folder it finds 2" in n for n in notes)
    (tmp_path / "other.json").write_text("[1]")
    with pytest.raises(ValueError, match="not a recipe"):
        read_recipe(tmp_path / "other.json", now)


def test_a_split_can_be_repeated_from_its_recipe(study, tmp_path, capsys):
    study(24)
    parts = []
    for out, options in (("a", ["--needs", "t2", "--even", "IDH", "--seed", "7", "--shares", "60", "20", "20"]), ("b", ["--recipe", ""])):
        (tmp_path / out).mkdir()
        if out == "b":
            options[1] = str(next((tmp_path / "a").glob("*/recipe.json")))
        assert main(["split", str(study.folder), str(tmp_path / out), *options]) == 0
        parts.append(next((tmp_path / out).glob("*/split.csv")).read_text())
    assert parts[0] == parts[1] and "test" in parts[0]
    split = json.loads(next((tmp_path / "b").glob("*/recipe.json")).read_text(encoding="utf-8"))["split"]
    assert split == {"shares": [60, 20, 20], "seed": 7, "even": ["IDH"]}


def test_a_split_without_a_recipe_has_none(study, tmp_path):
    library = study(6)
    result = save_split(library, library.series, [], tmp_path)
    assert not (result.folder / "recipe.json").exists()


# ---- nnU-Net


def test_nnunet_folder(study, tmp_path):
    library = study(12, without={(3, "t2"), (5, "seg")})
    assert usual_images(cases_of(library, library.series)) == [("flair", 11), ("t1", 11), ("t2", 10)]
    result = save_nnunet(library, library.series, [], tmp_path / "glioma" / "..")
    assert result.folder.name == "Dataset100_glioma" and result.saved == 40
    assert [reason for _, reason in result.held_back] == ["No t2 on the same grid."]

    about = json.loads((result.folder / "dataset.json").read_text())
    assert about["channel_names"] == {"0": "flair", "1": "t1", "2": "t2"} and about["numTraining"] == 10
    assert about["labels"] == {"background": 0, "Label 1": 1, "Label 4": 2} and "4 is now 2" in " ".join(result.changed)
    labels, _ = load_volume(str(result.folder / "labelsTr/case_000.nii.gz"))
    assert np.unique(labels).tolist() == [0, 1, 2] and labels[8, 8, 5] == 2 and labels[3, 3, 2] == 1
    image, _ = load_volume(str(result.folder / "imagesTr/case_000_0002.nii.gz"))
    before, _ = load_volume(str(study.folder / "case_000/case_000_t2.nii"))
    assert np.array_equal(image, before)

    rounds = json.loads((result.folder / "splits_final.json").read_text())
    cases = {p.name[:-7] for p in (result.folder / "labelsTr").iterdir()}
    assert len(rounds) == 5 and sorted(c for r in rounds for c in r["val"]) == sorted(cases)
    assert all(set(r["train"]) | set(r["val"]) == cases and not set(r["train"]) & set(r["val"]) for r in rounds)
    with open(result.folder / "cases.csv", encoding="utf-8-sig") as file:
        assert {row["case"] for row in csv.DictReader(file)} == cases
    assert save_nnunet(library, library.series, [], tmp_path, images=["T1"]).folder.name == "Dataset101_glioma"


def test_nnunet_from_contours_with_overlap(tmp_path):
    """Real phantom files of pydicom would be too large here, so the painting is tested by itself."""
    from scantidy.save.nnunet import _one_layer

    body, organ = np.zeros((6, 6, 2), np.uint8), np.zeros((6, 6, 2), np.uint8)
    body[1:5, 1:5], organ[2:4, 2:4] = 1, 2
    for layers in ([body, organ], [organ, body]):
        label = _one_layer(layers)
        assert label[2, 2, 0] == 2 and label[1, 1, 0] == 1 and label[0, 0, 0] == 0


def test_nnunet_says_why_it_cannot(study, make_scan, tmp_path):
    library = study(4)
    with pytest.raises(ValueError, match="Choose from these images: flair, t1, t2"):
        save_nnunet(library, library.series, [], tmp_path, images=["pet"])
    make_scan("a")
    alone = scan(make_scan.folder)
    with pytest.raises(ValueError, match="learns from segmentations"):
        save_nnunet(alone, alone.series, [], tmp_path)
    assert not list(tmp_path.glob("Dataset*"))
    assert structures_of(next(s for s in library.series if s.is_mask).first) is not None


def test_nnunet_labels_that_are_not_everywhere_are_mentioned(study, tmp_path):
    study(8)
    for i in range(6):
        path = study.folder / f"case_{i:03d}/case_{i:03d}_seg.nii"
        mask = np.zeros(SHAPE, np.uint8)
        mask[3:6, 3:6, 2:5] = 1
        path.write_bytes(make_nifti(mask, np.eye(4)))
    library = scan(study.folder)
    told = " ".join(save_nnunet(library, library.series, [], tmp_path).changed)
    assert "Not marked in all 8 cases: Label 4 in 2." in told


# ---- images that do not fit


def heads(swap=(), turned=(), shift=(400, 900, 200)):
    """Three sequences of one head per patient: the same places are bright and dark in the same sequence."""
    grid = np.mgrid[-1:1:48j, -1:1:48j]
    apart = np.hypot(grid[0] / 0.9, grid[1] / 0.7)

    def image(i, sequence):
        if i in swap:
            sequence = {"t1": "t2", "t2": "t1"}.get(sequence, sequence)
        inner, outer = {"flair": (500, 900), "t1": (900, 500), "t2": (300, 1200)}[sequence]
        plane = np.where(apart < 0.35 + 0.01 * (i % 5), inner, np.where(apart < 0.9, outer, 0)) + (apart < 0.9) * texture(i, 48) * 0.1
        voxels = np.repeat(plane[:, :, None], 12, axis=2).astype(np.int16)
        if (i, sequence) in turned:
            voxels[:24] = 0
        return voxels

    return image


def test_swapped_names_are_found(study, capsys):
    library = study(30, images=heads(swap={4, 17}))
    found = check_images(library)
    assert {(s.patient, s.name, f.code) for s, f in found} == {(p, n, "swapped") for p in ("case_004", "case_017") for n in ("t1", "t2")}
    assert "This t1 looks like a t2" in next(f.text for s, f in found if s.name == "t1")
    assert main(["check", str(study.folder), "--images"]) == 0 and "looks like a t2" in capsys.readouterr().out


def test_a_damaged_image_is_found_and_good_ones_are_not(study):
    assert check_images(study(30, images=heads(turned={(9, "flair")})))[0][0].name == "flair"


def test_few_patients_say_nothing(study):
    assert check_images(study(8, images=heads(swap={4}))) == []


def test_verdict(study, make_scan):
    from scantidy.check.library import verdict

    assert verdict(study(3)).endswith("No problems found.")
    for z in (0, 1, 2, 3, 6, 7, 8):
        make_scan(f"{z}", z=z)
    assert "1 patient with a problem" in verdict(scan(make_scan.folder))
    assert Path(study.folder).exists()
