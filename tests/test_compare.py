"""The same people or images in two folders."""

import csv
import io

import numpy as np
import pytest

from pictures import texture
from PIL import Image as Pillow

from scantidy.learn.compare import compare
from scantidy.main import main
from scantidy.scan import scan


@pytest.fixture
def two(make_scan, tmp_path):
    """Training with A, B, C and D. The test set has B again, C under another number, and the image of D without a name."""
    for i, patient in enumerate("ABCD"):
        for z in range(3):
            make_scan(f"{patient}/{z}", z=z, folder="train", series=f"1.{i}", StudyInstanceUID=f"1.{i}", PatientID=f"HOSP{patient}", PatientName="",
                      PatientBirthDate="", pixels=texture(10 * i + z))  # fmt: skip
    for i, (patient, seed) in enumerate((("HOSPB", 100), ("ARC-0003", 110), ("", 30), ("ARC-0009", 120))):
        for z in range(3):
            make_scan(f"{i}/{z}", z=z, folder="test", series=f"2.{i}", StudyInstanceUID=f"2.{i}", PatientID=patient, PatientName="",
                      PatientBirthDate="", pixels=texture(seed + z))  # fmt: skip
    return tmp_path / "train", tmp_path / "test"


def test_people_and_images_in_both(two):
    result = compare(scan(two[0]), two[1])
    assert [(s.first, s.second, s.why) for s in result.found] == [("HOSPB", "HOSPB", ["same patient ID"]), ("HOSPD", "", ["same image"])]
    assert result.headline == "1 patient and 1 image are in both folders" and result.people == (4, 3)
    assert result.found[1].first_file.startswith("D/") and result.found[1].second_file.startswith("2/")


@pytest.mark.parametrize("where", [0, 1])
def test_a_table_in_either_folder_finds_other_numbers(two, where):
    rows = [("a", "b"), ("HOSPC", "ARC-0003"), ("HOSPA", "ARC-0001"), ("HOSPZ", "ARC-0009")]
    (two[where] / "who.csv").write_text("\n".join(",".join(r) for r in rows))
    result = compare(scan(two[0]), two[1])
    assert ("HOSPC", "ARC-0003", ["same patient ID"]) in [(s.first, s.second, s.why) for s in result.found]
    assert any("who.csv" in n for n in result.notes)


def test_nobody(two, make_scan, tmp_path):
    make_scan(
        "x", folder="other", series="9", StudyInstanceUID="9", PatientID="Z", PatientName="", PatientBirthDate="", pixels=texture(500)
    )
    result = compare(scan(two[0]), tmp_path / "other")
    assert not result.found and result.headline == "Nobody was found in both folders"


def test_same_or_inside(two):
    for other in (two[0], two[0] / "A", two[0].parent):
        with pytest.raises(ValueError, match="the same, or one lies inside"):
            compare(scan(two[0]), other)


def test_photos_saved_again(tmp_path):
    for i in range(6):
        picture = Pillow.fromarray(np.clip(texture(i, 160) / 6, 0, 255).astype(np.uint8))
        (tmp_path / "a").mkdir(exist_ok=True), (tmp_path / "b").mkdir(exist_ok=True)
        picture.save(tmp_path / "a" / f"{i}.png")
        if i == 0:
            picture.save(tmp_path / "b" / "again.png")
        if i < 2:
            smaller = io.BytesIO()
            picture.resize((120, 120)).save(smaller, "JPEG", quality=70)
            (tmp_path / "b" / f"copy {i}.jpg").write_bytes(smaller.getvalue())
    result = compare(scan(tmp_path / "a"), tmp_path / "b")
    assert {(s.first_file, s.second_file) for s in result.found} == {
        ("0.png", "again.png"),
        ("0.png", "copy 0.jpg"),
        ("1.png", "copy 1.jpg"),
    }
    assert result.headline == "3 images are in both folders"


def test_command_line(two, tmp_path, capsys):
    assert main(["compare", str(two[0]), str(two[1]), "--save", str(tmp_path / "x.csv")]) == 1
    out = capsys.readouterr().out
    assert "HOSPB" in out and "4 patients" in out
    with open(tmp_path / "x.csv", encoding="utf-8-sig") as stream:
        assert [r["why"] for r in csv.DictReader(stream)] == ["same patient ID", "same image"]


def test_scans_and_photos_together(two, make_photo):
    make_photo("a.jpg", folder="train"), make_photo("b.jpg", folder="test", color="green")
    assert len(compare(scan(two[0]), two[1]).found) >= 2
