"""What tables in the folder say about the patients: choosing by it, and spreading it evenly."""

import csv

import numpy as np
import pytest

from scantidy.learn.divide import Plan
from scantidy.learn.split import save_split
from scantidy.main import main
from scantidy.read.nifti import make_nifti
from scantidy.read.tables import main_facts
from scantidy.scan import scan
from scantidy.settings import read_choice

PEOPLE = 60


def write(path, rows, mark=","):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        csv.writer(stream, delimiter=mark).writerows(rows)


@pytest.fixture
def folder(tmp_path):
    """NIfTI files say nothing about the patient. A third has the mutation, and it is unknown for ten."""
    random = np.random.default_rng(0)
    folder = tmp_path / "in"
    for i in range(PEOPLE):
        (folder / f"sub-{i:02d}").mkdir(parents=True)
        voxels = random.integers(0, 900, (12, 12, 6)).astype(np.int16)
        (folder / f"sub-{i:02d}" / f"sub-{i:02d}_t1.nii").write_bytes(make_nifti(voxels, np.eye(4)))
    return folder


def long(folder):
    rows = [("patient_id", "group", "name", "value", "source")]
    for i in range(PEOPLE):
        if i >= 10:
            rows.append((f"sub-{i:02d}", "Markers", "IDH", "mutant" if i % 3 == 0 else "wildtype", "x"))
        rows += [(f"sub-{i:02d}", "Mutations", "EGFR", f"A{i % 4}V", "x"), (f"sub-{i:02d}", "Expression", "EGFR", str(100 + i), "x")]
        if i < 40:
            rows.append((f"sub-{i:02d}", "Mutations", "TP53", f"R{i}C", "x"))  # everyone has another one
        rows.append((f"sub-{i:02d}", "Outcome", "Overall survival", f"{i} months, {'died' if i % 2 else 'alive'}", "x"))
    write(folder / "molecular.csv", rows)


def wide(folder, mark=";"):
    rows = [("Subject", "age_at_scan", "sex", "site", "scan", "note")]
    rows += [
        (f"sub-{i:02d}", 20 + i, "FM"[i % 2], "Rome", f"sub-{i:02d}/sub-{i:02d}_t1.nii", f"free text {i}" + "x" * i) for i in range(PEOPLE)
    ]
    write(folder / "people.csv", rows, mark)


def test_one_row_per_fact(folder):
    long(folder)
    facts = {f.title: f for f in scan(folder).facts}
    assert set(facts) == {"IDH", "EGFR (mutations)", "EGFR (expression)", "TP53", "Overall survival"}
    assert facts["IDH"].groups() == ["mutant", "wildtype"] and len(facts["IDH"].found) == 50
    assert facts["EGFR (expression)"].ranged and facts["Overall survival"].ranged and not facts["EGFR (mutations)"].ranged


def test_one_row_per_patient(folder):
    wide(folder)
    library = scan(folder)
    assert [f.title for f in library.facts] == ["age at scan", "sex"]  # one site for all, file names and notes choose nothing
    assert [f.title for f in main_facts(library)] == ["sex"]


@pytest.mark.parametrize("asked, count", [
    (["IDH=mutant"], 16), (["idh=none"], 10), (["Overall survival=30.."], 30), (["age at scan=20..29", "sex=F"], 5), (["age_at_scan=25"], 1),
    (["IDH=mutant", "sex=M"], 8), (["EGFR (mutations)=A1V"], 15), (["TP53=any"], 40), (["TP53=none"], 20),
])  # fmt: skip
def test_patients_are_found(folder, asked, count):
    long(folder), wide(folder)
    library = scan(folder)
    assert len(read_choice(asked, library.series, library).pick(library.series, library)) == count


def test_the_table_that_knows_more_has_the_short_name(folder):
    long(folder)
    write(folder / "a.csv", [("patient", "idh"), *((f"sub-{i:02d}", "wt" if i % 2 else "mut") for i in range(10))])
    facts = {f.title: len(f.found) for f in scan(folder).facts}
    assert facts["IDH"] == 50 and facts["idh (a.csv)"] == 10


def test_a_fact_is_spread_evenly(folder, tmp_path):
    long(folder)
    library = scan(folder)
    (tmp_path / "out").mkdir()
    result = save_split(library, library.series, [], tmp_path / "out", Plan(even=("IDH",)))
    with open(result.folder / "patients.csv", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    share = {
        p: [sum(r["part"] == p and r["IDH"] == v for r in rows) for v in ("mutant", "wildtype", "not stored")]
        for p in ("train", "validation", "test")
    }
    assert all(
        abs(part[k] - s * total) <= 1.5 for part, s in zip(share.values(), (0.7, 0.15, 0.15)) for k, total in enumerate((16, 34, 10))
    )
    assert any(n.startswith("IDH in train / validation / test: wildtype ") for n in result.notes)
    assert "IDH are spread evenly" in (result.folder / "dataset card.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("name, answer", [("TP53", "40 different values"), ("Nonsense", "There is: EGFR (mutations), IDH")])
def test_what_cannot_be_spread_is_explained(folder, tmp_path, capsys, name, answer):
    long(folder)
    (tmp_path / "out").mkdir()
    assert main(["split", str(folder), str(tmp_path / "out"), "--even", name]) == 2
    assert answer in capsys.readouterr().err


def test_command_line(folder, tmp_path, capsys):
    long(folder)
    (tmp_path / "out").mkdir()
    assert main(["fields", str(folder)]) == 0
    assert any(line.split() == ["IDH", "mutant,", "wildtype"] for line in capsys.readouterr().out.splitlines())
    assert main(["split", str(folder), str(tmp_path / "out"), "--even", "idh", "--with", "EGFR (mutations)=A1V"]) == 0
    assert "Chosen: 15 patients" in capsys.readouterr().out


@pytest.mark.parametrize("rows", [
    [("visit", "score"), *((str(i), str(i % 3)) for i in range(20))],  # numbers that are nobody
    [("patient", "x"), ("somebody", "1"), ("else", "2")],
    [("a",)],
])  # fmt: skip
def test_other_tables_say_nothing(folder, rows):
    write(folder / "t.csv", rows)
    assert not scan(folder).facts


def test_numbers_as_patients_need_a_column_that_says_so(make_scan):
    for i in range(6):
        make_scan(f"{i}", series=f"1.{i}", StudyInstanceUID=f"1.{i}", PatientID=str(i), PatientName="")
    write(make_scan.folder / "t.csv", [("visit", "grade"), *((i, i % 2) for i in range(6))])
    assert not scan(make_scan.folder).facts
    write(make_scan.folder / "t.csv", [("patient", "grade"), *((i, i % 2) for i in range(6))])
    assert [f.title for f in scan(make_scan.folder).facts] == ["grade"]


def test_a_copy_can_take_the_table_along(folder, tmp_path):
    long(folder)
    names = ["patient,name,born,age,note"] + [f"sub-{i:02d},Name{i},19{40 + i % 50}-01-02,{40 + i},x" for i in range(PEOPLE)]
    (folder / "people.csv").write_text("\n".join(names))
    library = scan(folder)
    can = {f.title for f in library.facts if f.shareable}
    assert "IDH" in can and "age" in can and not can & {"born", "name", "TP53"}
    (tmp_path / "out").mkdir()
    for command in ("volumes", "share"):
        assert main([command, str(folder), str(tmp_path / "out"), "--keep-faces", "--add", "IDH", "--add", "age"]) == 0
        [made] = [p for p in (tmp_path / "out").iterdir() if (command == "volumes") == ("volumes" in p.name)]
        with open(made / "patients.csv", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == PEOPLE and all(r["patient"].startswith("P-") for r in rows) and [r["IDH"] for r in rows].count("mutant") == 16
        assert sum(r["age"] == "90 or older" for r in rows) == 10 and not any(int(r["age"]) > 89 for r in rows if r["age"].isdigit())
        assert {r["patient"] for r in rows} >= {p.name for p in made.rglob("P-*") if p.is_dir()}
        assert not any("sub-" in p.read_text(encoding="utf-8-sig") for p in made.glob("*.csv"))
    assert main(["volumes", str(folder), str(tmp_path / "out"), "--add", "born"]) == 2


def test_short_names_stay_in_the_export(folder, tmp_path):
    (tmp_path / "out").mkdir()
    assert main(["volumes", str(folder), str(tmp_path / "out"), "--keep-faces"]) == 0
    [made] = (tmp_path / "out").iterdir()
    assert {p.name for p in made.rglob("*.nii.gz")} == {"001_t1.nii.gz"}
