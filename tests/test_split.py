import csv
import gzip
import json
import os
import tempfile

from pathlib import Path

import numpy as np
import pydicom
import pytest

from PIL import Image as Pillow

from scantidy.learn.cases import PARTS
from scantidy.learn.split import save_split
from scantidy.read.nifti import make_nifti
from scantidy.scan import scan

LISTED = "utf-8-sig"


def texture(seed, side=128):
    """An image with its own structure at several scales, like tissue."""
    rng = np.random.default_rng(seed)
    layers = [
        np.asarray(Pillow.fromarray(rng.random((n, n), np.float32)).resize((side, side), Pillow.Resampling.BICUBIC)) for n in (5, 11, 23)
    ]
    image = sum(layers)
    return ((image - image.min()) / np.ptp(image) * 1500).astype(np.int16)


def rows(result, name="split.csv"):
    return list(csv.DictReader(open(result.folder / name, encoding=LISTED)))


def split(folder, out, **options):
    library = scan(folder)
    out.mkdir(exist_ok=True)
    return save_split(library, library.series, library.photos, out, **options)


@pytest.fixture
def cohort(make_scan):
    """20 patients with two visits each."""
    for p in range(20):
        for visit in range(2):
            name = {"PatientID": f"P{p:02d}", "PatientName": f"Name{p}^X", "PatientSex": "FM"[p % 2], "StudyInstanceUID": f"1.{p}.{visit}"}
            for z in range(3):
                make_scan(f"{p}-{visit}-{z}", z=z, series=f"1.{p}.{visit}.1", pixels=texture(100 * p + 10 * visit + z), **name)
    return make_scan


def test_no_patient_is_in_two_parts(cohort, tmp_path):
    result = split(cohort.folder, tmp_path / "out")
    parts = {}
    for row in rows(result):
        parts.setdefault(row["patient"], set()).add(row["part"])
    assert len(parts) == 20 and all(len(p) == 1 for p in parts.values())
    assert [result.counts[p][0] for p in PARTS] == [14, 3, 3]
    assert len(rows(result, "files.csv")) == 120


def test_sexes_are_spread_evenly(cohort, tmp_path):
    result = split(cohort.folder, tmp_path / "out", shares=(50, 0, 50))
    assert result.counts["train"][0] == result.counts["test"][0] == 10
    female = sum(int(r["patient"][1:]) % 2 == 0 for r in rows(result) if r["part"] == "test")
    assert female == 10  # 5 women with two visits each


def test_same_scan_under_another_id_stays_together(cohort, tmp_path):
    """Recompressed, with other intensities, another ID and no name: only the image gives it away."""
    for z in range(3):
        path = cohort(f"copy-{z}", z=z, series="9.9", pixels=(texture(z) * 0.5 + 40).astype(np.int16), PatientID="NEW", PatientName="A",
                      PatientBirthDate="", StudyInstanceUID="9")  # fmt: skip
        ds = pydicom.dcmread(path)
        ds.compress("1.2.840.10008.1.2.5")
        ds.save_as(path)
    part = {r["patient"]: (r["part"], r["group"]) for r in rows(split(cohort.folder, tmp_path / "out"))}
    assert part["NEW"] == part["P00"]
    assert len({group for _, group in part.values()}) == 20


def test_split_is_repeatable_and_grows_without_moving_anyone(cohort, tmp_path):
    first = split(cohort.folder, tmp_path / "a")
    assert rows(first) == rows(split(cohort.folder, tmp_path / "b"))
    assert rows(first) != rows(split(cohort.folder, tmp_path / "c", seed=1))
    for p in range(20, 30):
        cohort(f"{p}", series=f"1.{p}", pixels=texture(9000 + p), PatientID=f"P{p}", PatientName=f"N{p}", StudyInstanceUID=f"2.{p}")
    later = split(cohort.folder, tmp_path / "d", keep=first.folder / "files.csv")
    before, after = ({r["patient"]: r["part"] for r in rows(x)} for x in (first, later))
    assert len(after) == 30 and all(after[p] == part for p, part in before.items())


def test_card_names_nobody_and_warns(make_scan, tmp_path):
    for i in range(24):
        label, maker = ("healthy", "GE") if i % 2 else ("tumour", "SIEMENS")
        make_scan(f"{label}/Kowalska{i}/1", series=f"1.{i}", StudyInstanceUID=f"1.{i}", PatientID=f"KOW{i}", PatientName=f"Kowalska^{i}",
                  PatientBirthDate=f"19{40 + i}0101", Manufacturer=maker, pixels=texture(i % 23))  # fmt: skip
    result = split(make_scan.folder, tmp_path / "out")
    card = (result.folder / "dataset card.md").read_text(encoding="utf-8")
    assert "kow" not in card.lower()
    assert any("Manufacturer" in n and "100% of" in n for n in result.notes)
    assert "| healthy |" in card and "To be answered by you" in card


def test_an_existing_split_is_checked(tmp_path):
    for part, seeds in {"Training": range(40), "Testing": range(30, 50)}.items():
        for seed in seeds:
            path = tmp_path / "in" / part / ("tumour" if seed % 2 else "healthy") / f"{seed}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            quality, side = (95, 128) if part == "Training" else (60, 100)
            Pillow.fromarray((texture(seed) // 6).astype(np.uint8)).resize((side, side)).save(path, quality=quality)
    result = split(tmp_path / "in", tmp_path / "out")
    assert any("10 of 20 in “test” (50%)" in n for n in result.notes)
    assert len(rows(result, "equal images.csv")) == 10


def test_too_few_patients(make_scan, tmp_path):
    make_scan("a")
    with pytest.raises(ValueError, match="1 independent group of patients"):
        split(make_scan.folder, tmp_path / "out")
    assert not any(Path(tmp_path / "out").iterdir())


def test_many_images_use_the_short_comparison(monkeypatch):
    from scantidy.learn.recognise import describe, lookalikes

    looks = [describe(texture(i, 96)).astype(np.float32) for i in range(700)]
    small = lookalikes([*looks, *looks[:7]])
    big = lookalikes(
        [None, *looks, *([v * 1.0 for v in np.random.default_rng(1).normal(size=(3400, 48 * 48)).astype(np.float32) / 48]), *looks[:7]]
    )
    assert len(small) == 7 and len(big) == 7


@pytest.mark.parametrize("patients", [3, 4, 5, 7, 11, 40])
def test_no_part_stays_empty_and_shares_are_close(make_scan, tmp_path, patients):
    for i in range(patients):  # every patient from another manufacturer: the hardest case for spreading evenly
        make_scan(
            f"{i}",
            series=f"1.{i}",
            StudyInstanceUID=f"1.{i}",
            PatientID=f"P{i}",
            PatientName=f"N{i}",
            Manufacturer=f"M{i}",
            pixels=texture(i),
        )
    counts = [groups for groups, _ in split(make_scan.folder, tmp_path / "out").counts.values()]
    assert sum(counts) == patients and min(counts) >= 1
    assert all(abs(c - share * patients) <= 1.6 for c, share in zip(counts, (0.7, 0.15, 0.15)))


def turned(image, how):
    import cv2

    image = np.clip(image / 6, 0, 255).astype(np.uint8)
    if how == "mirrored":
        return image[:, ::-1]
    if how == "cropped":
        return image[: int(0.8 * image.shape[0]), int(0.2 * image.shape[1]) :]
    centre = (image.shape[1] / 2, image.shape[0] / 2)
    return cv2.warpAffine(image, cv2.getRotationMatrix2D(centre, 25, 1), image.shape[::-1])


@pytest.mark.parametrize("how", ["mirrored", "cropped", "turned"])
def test_altered_copies_stay_together(tmp_path, how):
    folder = tmp_path / "in"
    folder.mkdir()
    for seed in range(8):
        Pillow.fromarray(np.clip(texture(seed, 256) / 6, 0, 255).astype(np.uint8)).save(folder / f"{seed}.png")
        Pillow.fromarray(np.ascontiguousarray(turned(texture(seed, 256), how))).save(folder / f"{seed} again.png")
    groups = {}
    for row in rows(split(folder, tmp_path / "out")):
        groups.setdefault(row["group"], []).append(row["first file"])
    assert sorted(sorted(g) for g in groups.values()) == [[f"{i} again.png", f"{i}.png"] for i in range(8)]


def test_patients_from_a_table(tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    for i in range(30):
        Pillow.fromarray(np.clip(texture(i, 96) / 6, 0, 255).astype(np.uint8)).save(folder / f"{i}.png")
    table = tmp_path / "who.csv"
    table.write_text("file,patient\n" + "".join(f"{i}.png,person {i // 3}\n" for i in range(30)))
    result = split(folder, tmp_path / "out", patients=table)
    parts = {}
    for row in rows(result):
        parts.setdefault(row["patient"], set()).add(row["part"])
    assert len(parts) == 10 and all(len(p) == 1 for p in parts.values())
    assert not any("patient is unknown" in note for note in result.notes)


def test_wrong_labels_are_found():
    from scantidy.learn.labels import doubtful_labels
    from scantidy.learn.recognise import Look

    rng = np.random.default_rng(0)
    truth = np.arange(300) % 3
    nothing = np.zeros((0, 2)), np.zeros((0, 128))
    looks = [
        Look(np.zeros(1), *nothing, nothing, (np.eye(3)[t].repeat(20) + rng.normal(0, 0.5, 60)).astype(np.float32), np.zeros((1, 1)))
        for t in truth
    ]
    given = truth.copy()
    given[:12] = (given[:12] + 1) % 3
    found = doubtful_labels(looks, [f"label {g}" for g in given], list(range(300)))
    assert {i for i, _, _ in found} >= set(range(11)) and len(found) <= 14
    assert doubtful_labels(looks, [f"label {g}" for g in rng.permutation(given)], list(range(300))) == []


def test_split_is_the_same_on_another_computer(cohort, tmp_path):
    import shutil

    moved = tmp_path / "somewhere else" / "data"
    shutil.copytree(cohort.folder, moved)
    first, second = split(cohort.folder, tmp_path / "a"), split(moved, tmp_path / "b")
    assert {r["patient"]: r["part"] for r in rows(first)} == {r["patient"]: r["part"] for r in rows(second)}


def test_the_same_lettering_does_not_make_two_people_one():
    """Two different pictures with the same large markers. Found on real chest X-rays with printed scores."""
    import cv2

    from scantidy.learn.recognise import in_arrangement, laid_over, look

    def picture(seed):
        rough = np.random.default_rng(seed).integers(40, 200, (12, 12), np.uint8)
        image = cv2.GaussianBlur(cv2.resize(rough, (640, 640), interpolation=cv2.INTER_CUBIC), (0, 0), 9)
        for number, (x, y) in enumerate([(30, 80), (30, 300), (30, 560), (460, 80), (460, 300), (460, 560)]):
            cv2.putText(image, f"CXR {number}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 255, 5)
        return image

    def seen(image):
        path = os.path.join(tempfile.mkdtemp(), "x.png")
        cv2.imwrite(path, image)
        return look(("photo", [path]))

    one, other, copy = seen(picture(1)), seen(picture(2)), seen(cv2.resize(picture(1), (400, 400), interpolation=cv2.INTER_AREA))
    for partner, same in ((other, False), (copy, True)):
        count, move = in_arrangement(one.places, one.points, partner.places, partner.points)
        assert count >= 12 and (laid_over(one.small, partner.small, move) >= 0.75) is same


def test_in_rounds_everyone_is_tested_once(cohort, tmp_path):
    result = split(cohort.folder, tmp_path / "out", folds=5)
    people = {r["patient"]: r["part"] for r in rows(result, "patients.csv")}
    assert len(rows(result, "patients.csv")) == len(people) == 20
    assert {part: list(people.values()).count(part) for part in people.values()} == {f"fold {n}": 4 for n in range(1, 6)}
    assert list(result.counts) == [f"fold {n}" for n in range(1, 6)] and not (result.folder / "splits_final.json").exists()
    assert "5 rounds" in result.notes[0] and "5 rounds" in (result.folder / "dataset card.md").read_text(encoding="utf-8")


def volumes(folder, names):
    random = np.random.default_rng(0)
    for scan_name, mask_name in names:
        voxels = random.integers(0, 900, (16, 16, 8)).astype(np.int16)
        for name, data in ((scan_name, voxels), (mask_name, (voxels > 700).astype(np.uint8))):
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(gzip.compress(make_nifti(data, np.eye(4))))


@pytest.mark.parametrize("scan_name, mask_name, case", [
    ("imagesTr/Hip_{:03d}_0000.nii.gz", "labelsTr/Hip_{:03d}.nii.gz", "Hip_{:03d}"),
    ("BraTS2021_{0:05d}/BraTS2021_{0:05d}_flair.nii.gz", "BraTS2021_{0:05d}/BraTS2021_{0:05d}_seg.nii.gz", "BraTS2021_{:05d}"),
])  # fmt: skip
def test_nnunet_can_read_the_rounds(tmp_path, scan_name, mask_name, case):
    volumes(tmp_path / "in", [(scan_name.format(i), mask_name.format(i)) for i in range(12)])
    result = split(tmp_path / "in", tmp_path / "out", folds=5)
    made = json.loads((result.folder / "splits_final.json").read_text())
    everyone = {case.format(i) for i in range(12)}
    assert len(made) == 5 and all(set(r) == {"train", "val"} for r in made)
    assert all(set(r["train"]) | set(r["val"]) == everyone and not set(r["train"]) & set(r["val"]) for r in made)
    assert sorted(name for r in made for name in r["val"]) == sorted(everyone)
    assert any("12 cases" in n and "nnU-Net" in n for n in result.notes)


def test_no_file_for_nnunet_if_all_masks_have_the_same_name(tmp_path):
    volumes(tmp_path / "in", [(f"sub-{i}/t1.nii.gz", f"sub-{i}/seg.nii.gz") for i in range(6)])
    result = split(tmp_path / "in", tmp_path / "out", folds=3)
    assert not (result.folder / "splits_final.json").exists() and any("No file for nnU-Net" in n for n in result.notes)


def test_rounds_can_grow_and_are_not_mixed_with_other_parts(cohort, tmp_path):
    once, five = split(cohort.folder, tmp_path / "a"), split(cohort.folder, tmp_path / "b", folds=5)
    again = split(cohort.folder, tmp_path / "c", folds=5, seed=9, keep=five.folder / "files.csv")
    assert [r["part"] for r in rows(again, "patients.csv")] == [r["part"] for r in rows(five, "patients.csv")]
    with pytest.raises(ValueError, match="other parts: test, train, validation"):
        split(cohort.folder, tmp_path / "d", folds=5, keep=once.folder / "files.csv")
    with pytest.raises(ValueError, match="Between 2 and 20"):
        split(cohort.folder, tmp_path / "e", folds=1)
