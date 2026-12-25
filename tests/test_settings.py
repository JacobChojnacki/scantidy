"""Finding patients by how they were scanned, and one person under two numbers."""

import csv

import numpy as np
import pytest

from scantidy.learn.split import save_split
from scantidy.main import main
from scantidy.model import Library
from scantidy.scan import scan
from scantidy.settings import SETTINGS, field_strength, maker, read_choice, values_in


def read(path):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def split(folder, out):
    library = scan(folder)
    out.mkdir()
    return save_split(library, library.series, library.photos, out)


BY_WORD = {s.word: s for s in SETTINGS}


@pytest.fixture
def scanners(make_scan):
    """Four patients. The first has a second scan with another kernel."""
    made = [("A", "SIEMENS", "120", "B30f"), ("A", "SIEMENS", "120", "B70f"), ("B", "Siemens Healthineers", "120.0", "B30s"),
            ("C", "GE MEDICAL SYSTEMS", "120", "STANDARD"), ("D", "Philips", "100", "B")]  # fmt: skip
    for n, (patient, name, voltage, kernel) in enumerate(made):
        make_scan(f"{n}", series=f"1.{n}", StudyInstanceUID=f"1.{n}", PatientID=patient, PatientName=patient, Manufacturer=name, KVP=voltage,
                  ConvolutionKernel=kernel)  # fmt: skip
    return scan(make_scan.folder)


@pytest.mark.parametrize(
    "written, shown",
    [("SIEMENS", "Siemens"), ("Siemens AG, Healthcare", "Siemens"), ("G.E. Medical Systems", "GE"), ("CANON_MEC", "Canon (Toshiba)"),
     ("Gemini", "Gemini"), ("Acme  Products", "Acme Products"), ("", "")],
)  # fmt: skip
def test_one_name_per_manufacturer(written, shown):
    assert maker(written) == shown


@pytest.mark.parametrize(
    "written, shown", [("3", "3 T"), ("2.89362", "3 T"), ("1.4939999", "1.5 T"), ("15000", "1.5 T"), ("0", ""), ("9.4", "9.4 T"), ("x", "")]
)
def test_field_strength_as_the_magnet_is_sold(written, shown):
    assert field_strength(written) == shown


@pytest.mark.parametrize(
    "asked, patients",
    [(["manufacturer=siemens"], "AAB"), (["voltage=120", "kernel=B30"], "AB"), (["voltage=120 kV"], "AABC"), (["kernel=b"], "D"),
     (["kernel=B30f", "kernel=B30s"], "AB")],
)  # fmt: skip
def test_scans_made_in_one_way(scanners, asked, patients):
    chosen = read_choice(asked, scanners.series, scanners).pick(scanners.series, scanners)
    assert "".join(sorted(s.patient for s in chosen)) == patients


def test_whole_patients_stay_complete(scanners):
    chosen = read_choice(["kernel=B70f"], scanners.series, scanners, whole=True).pick(scanners.series, scanners)
    assert sorted(s.get("ConvolutionKernel") for s in chosen) == ["B30f", "B70f"]


def test_values_are_counted_in_patients(scanners):
    assert values_in(scanners.series, BY_WORD["voltage"], scanners) == [("100 kV", 1), ("120 kV", 3)]


@pytest.mark.parametrize(
    "asked, answer", [("voltage=80", "There is: 100 kV, 120 kV"), ("colour=red", "Neither DICOM nor a table"), ("kernel=", "is not clear")]
)
def test_a_wrong_wish_is_explained(scanners, capsys, tmp_path, asked, answer):
    assert main(["table", scanners.root, str(tmp_path / "x.csv"), "--with", asked]) == 2
    assert answer in capsys.readouterr().err


def test_table_with_one_row_per_patient(scanners, tmp_path):
    assert main(["table", scanners.root, str(tmp_path / "x.csv"), "--patients", "--with", "manufacturer=siemens"]) == 0
    rows = read(tmp_path / "x.csv")
    assert [(r["patient"], r["series"], r["kernel"]) for r in rows] == [("A", "2", "B30f; B70f"), ("B", "1", "B30s")]


# ---- one person, two numbers


@pytest.fixture
def two_archives(make_scan):
    """30 people with an MR; ten of them also have a CT, stored under another number."""
    random = np.random.default_rng(1)

    def pixels():
        return random.integers(0, 2000, (128, 128), np.int16)

    for i in range(30):
        make_scan(f"mr/{i}", series=f"1.{i}", StudyInstanceUID=f"1.{i}", PatientID=f"MR-{i:03d}", PatientName="", PatientBirthDate="",
                  PatientSex="", Modality="MR", pixels=pixels())  # fmt: skip
        if i < 10:
            make_scan(f"ct/{i}", series=f"2.{i}", StudyInstanceUID=f"2.{i}", PatientID=f"CLINIC{i}", PatientName="", PatientBirthDate="",
                      PatientSex="", pixels=pixels())  # fmt: skip
    return make_scan.folder


def write(folder, rows, name="who.csv", mark=","):
    (folder / name).write_text("\n".join(mark.join(r) for r in rows), encoding="utf-8")


def pairs(count=30):
    return [("clinic number", "note", "scan"), *((f"CLINIC{i}", "x", f"MR-{i:03d}") for i in range(count))]


@pytest.mark.parametrize("mark", [",", ";", "\t"])
def test_a_table_in_the_folder_joins_the_numbers(two_archives, tmp_path, mark):
    write(two_archives, pairs(), mark=mark)
    library = scan(two_archives)
    assert library.patient_count == 30 and library.people_from == ["who.csv"]
    result = split(two_archives, tmp_path / "out")
    people = read(result.folder / "patients.csv")
    both = [p for p in people if p["CT"] and p["MR"]]
    assert len(people) == 30 and len(both) == 10 and all(p["patient"].startswith("CLINIC") for p in people)
    where = [sum(p["part"] == part for p in both) for part in ("train", "validation", "test")]
    assert where[0] >= 6 and min(where) >= 1  # people with both kinds are in every part
    assert any("10 patients have more than one ID here" in n and "who.csv" in n for n in result.notes)
    assert any(n.startswith("CT and MR: 10 patients") for n in result.notes)


def test_without_a_table_nobody_is_joined(two_archives):
    assert scan(two_archives).patient_count == 40


def test_kinds_are_not_labels(two_archives, tmp_path):
    write(two_archives, pairs())
    result = split(two_archives, tmp_path / "out")
    rows = read(result.folder / "split.csv")
    assert not any(r["label"] for r in rows) and not any("instead of the disease" in n for n in result.notes)


@pytest.mark.parametrize(
    "rows",
    [
        [("a", "b"), *((f"CLINIC{i}", f"MR-{i // 2:03d}") for i in range(10))],  # two people with one scan number
        [("case", "control"), *((f"MR-{i:03d}", f"MR-{i + 15:03d}") for i in range(15))],  # pairs of different people
        [("a", "b"), ("CLINIC1", "MR-001")],  # one line proves nothing
        [("a", "b")],
    ],
)
def test_a_doubtful_table_joins_nobody(two_archives, rows):
    write(two_archives, rows)
    assert scan(two_archives).patient_count == 40


def test_people_of_different_sex_are_not_joined(make_scan):
    for i in range(4):
        make_scan(f"a{i}", series=f"1.{i}", PatientID=f"MR-{i}", PatientSex="F")
        make_scan(f"b{i}", series=f"2.{i}", PatientID=f"CLINIC{i}", PatientSex="M")
    write(make_scan.folder, [("a", "b"), *((f"CLINIC{i}", f"MR-{i}") for i in range(4))])
    assert not scan(make_scan.folder).people


@pytest.mark.parametrize("content", [b"", b"\xff\xfe\x00bad\x80", b'"open quote,1\n2'])
def test_a_broken_table_does_no_harm(two_archives, content):
    (two_archives / "bad.csv").write_bytes(content)
    assert scan(two_archives).patient_count == 40


def test_empty_library():
    assert Library("").patient_count == 0
