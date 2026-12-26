"""The ways to divide: by chance, whole groups, chosen ones, the newest, and each group in turn."""

import csv
import json

from collections import defaultdict

import pytest

from pictures import texture

from scantidy.learn.divide import Plan
from scantidy.learn.split import save_split
from scantidy.learn.traits import traits_here
from scantidy.main import main
from scantidy.save.nnunet import save_nnunet
from scantidy.scan import scan

MAKERS = ["SIEMENS"] * 12 + ["GE MEDICAL SYSTEMS"] * 9 + ["Philips"] * 6 + ["Canon"] * 2 + ["Agfa"]


@pytest.fixture
def cohort(make_scan):
    """30 patients from five manufacturers, one more every year, with an age and a sex."""
    for p, made_by in enumerate(MAKERS):
        make_scan(
            f"{p}", series=f"1.{p}", pixels=texture(p), PatientID=f"P{p:02d}", PatientName=f"N{p}", StudyInstanceUID=f"2.{p}",
            Manufacturer=made_by, StudyDate=f"{1990 + p}0601", PatientAge=f"{20 + 2 * p:03d}Y", PatientSex="FM"[p % 2], EchoTime=str(80 + p),
        )  # fmt: skip
    return scan(make_scan.folder)


def divided(library, out, **plan):
    result = save_split(library, library.series, library.photos, out, Plan(**plan))
    with open(result.folder / "patients.csv", encoding="utf-8-sig") as stream:
        parts = defaultdict(set)
        for row in csv.DictReader(stream):
            parts[row["part"]].add(int(row["patient"][1:]))
    return result, parts


def makers(patients):
    return {MAKERS[p] for p in patients}


def test_whole_groups_are_never_separated(cohort, tmp_path):
    result, parts = divided(cohort, tmp_path, way="groups", by="manufacturer", even=("sex",))
    assert set(parts) == {"train", "validation", "test"} and sum(map(len, parts.values())) == 30
    assert not makers(parts["test"]) & makers(parts["train"] | parts["validation"]) and not makers(parts["validation"]) & makers(
        parts["train"]
    )
    assert len(parts["train"]) > 15
    assert any(n.startswith("Manufacturer in test: ") for n in result.notes) and any(
        n.startswith("Patient's Sex in ") for n in result.notes
    )


def test_whole_groups_in_rounds_with_a_test_apart(cohort, tmp_path):
    _, parts = divided(cohort, tmp_path, way="groups", by="manufacturer", folds=3, hold=20)
    assert set(parts) == {"fold 1", "fold 2", "fold 3", "test"}
    assert sum(len(makers(p)) for p in parts.values()) == 5


@pytest.mark.parametrize("by, test, expected", [
    ("manufacturer", ("ge",), range(12, 21)), ("manufacturer", ("Philips", "canon"), range(21, 29)), ("PatientAge", ("70..",), range(25, 30)),
    ("Echo Time", ("80..82",), range(3)), ("StudyDate", ("..1994",), range(5)), ("Patient's Sex", ("F",), range(0, 30, 2)),
])  # fmt: skip
def test_chosen_ones_are_the_test(cohort, tmp_path, by, test, expected):
    result, parts = divided(cohort, tmp_path, way="chosen", by=by, test=test)
    assert parts["test"] == set(expected) and len(parts["train"]) > 3 * len(parts["validation"]) > 0
    assert any(n.startswith("The test is everybody with") for n in result.notes)


def test_the_newest_are_the_test(cohort, tmp_path):
    result, parts = divided(cohort, tmp_path, way="last", by="StudyDate", shares=(60, 20, 20))
    assert parts == {"train": set(range(18)), "validation": set(range(18, 24)), "test": set(range(24, 30))}
    assert "test from 2014-06-01" in " ".join(result.notes)


def test_the_same_number_is_never_on_both_sides(make_scan, tmp_path):
    for p in range(20):
        make_scan(
            f"{p}",
            series=f"1.{p}",
            pixels=texture(p),
            PatientID=f"P{p:02d}",
            PatientName=f"N{p}",
            StudyInstanceUID=f"2.{p}",
            MagneticFieldStrength=1.5 if p < 13 else 3,
        )
    result, parts = divided(scan(make_scan.folder), tmp_path, way="last", by="field", shares=(80, 0, 20))
    assert parts["test"] == set(range(13, 20)) and "test from 3" in " ".join(result.notes)


def test_each_group_is_the_test_once(cohort, tmp_path):
    result, parts = divided(cohort, tmp_path, way="each", by="manufacturer")
    assert result.names == {"fold 1": "Siemens", "fold 2": "GE", "fold 3": "Philips", "fold 4": "others"}
    assert [len(parts[f"fold {n}"]) for n in range(1, 5)] == [12, 9, 6, 3]


def test_an_age_is_spread_in_four_groups(cohort, tmp_path):
    result, _ = divided(cohort, tmp_path, even=("PatientAge",))
    line = next(n for n in result.notes if n.startswith("Patient's Age in "))
    assert line.count("over") == 3 and "up to 32" in line and "over 62" in line


def test_the_same_plan_gives_the_same_split(cohort, tmp_path):
    first, second, other = (divided(cohort, tmp_path, way="groups", by="EchoTime", seed=s)[1] for s in (0, 0, 1))
    assert first == second != other


@pytest.mark.parametrize("plan, said", [
    ({"way": "groups"}, "Say by what"), ({"way": "chosen", "by": "manufacturer"}, "Choose who"), ({"way": "sideways"}, "no way"),
    ({"way": "chosen", "by": "manufacturer", "test": ("Fuji",)}, "There is: Siemens"), ({"way": "last", "by": "manufacturer"}, "holds words"),
    ({"way": "groups", "by": "sex"}, "only 2 groups"), ({"way": "each", "by": "PatientName"}, "Between 2 and 20"), ({"way": "last", "by": "date", "folds": 5}, "how many percent"),
    ({"way": "chosen", "by": "sex", "test": ("any",)}, "nobody is left"), ({"way": "groups", "by": "KVP"}, "only 1 group"), ({"way": "groups", "by": "FlipAngle"}, "No scan here has"), ({"way": "groups", "by": "Folder"}, "the same for all"),
    ({"shares": (0, 50, 50)}, "Shares must"), ({"folds": 5, "hold": 95}, "Between 0 and 80"), ({"even": ("PatientName",)}, "nearly one for each"),
])  # fmt: skip
def test_what_cannot_be_done_is_explained(cohort, tmp_path, plan, said):
    with pytest.raises(ValueError, match=said):
        divided(cohort, tmp_path, **plan)
    assert not list(tmp_path.glob("scantidy split*"))


def test_unknown_values_and_missing_answers_are_told(make_scan, tmp_path):
    for p in range(24):
        make_scan(
            f"{p}", series=f"1.{p}", pixels=texture(p), PatientID=f"P{p:02d}", PatientName=f"N{p}", StudyInstanceUID=f"2.{p}",
            Manufacturer="" if p < 4 else "GE" if p < 10 else "Philips", PatientSex="F" if p < 10 else "M",
        )  # fmt: skip
    library = scan(tmp_path / "in")
    result = save_split(library, library.series, [], tmp_path, Plan(way="chosen", by="manufacturer", test=("GE",), even=("sex",)))
    said = " ".join(result.warnings)
    assert "“Manufacturer” is not stored for 4 patients" in said and "Nobody in “test” has Patient's Sex: M" in said
    again = save_split(library, library.series, [], tmp_path, Plan(way="chosen", by="manufacturer", test=("GE", "not stored")))
    assert again.counts["test"][0] == 10 and not any("is not stored for" in w for w in again.warnings)


def test_what_there_is_to_divide_by(cohort):
    assert [t.title for t in traits_here(cohort, cohort.series)] == ["Manufacturer", "Patient's Sex", "Patient's Age", "Study Date"]


def test_hospitals_in_the_patient_id_and_folders(make_scan, tmp_path):
    for p in range(24):
        site = ("AA", "BB", "CC")[p % 3]
        make_scan(
            f"{site}/{p}", series=f"1.{p}", pixels=texture(p), PatientID=f"T-{site}-{p:03d}", PatientName=f"N{p}", StudyInstanceUID=f"2.{p}"
        )
    library = scan(tmp_path / "in")
    for by in ("Part 2 of the patient ID", "folder"):
        result = save_split(library, library.series, [], tmp_path, Plan(way="each", by=by))
        assert sorted(result.names.values()) == ["AA", "BB", "CC"] and [n for n, _ in result.counts.values()] == [8, 8, 8]


@pytest.mark.parametrize("options, recipe", [
    (["--groups", "manufacturer"], {"way": "groups", "by": "Manufacturer", "shares": [70, 15, 15]}),
    (["--test", "manufacturer=GE", "--test", "manufacturer=Philips", "--folds", "3"], {"way": "chosen", "by": "Manufacturer", "test": ["GE", "Philips"], "folds": 3}),
    (["--last", "StudyDate", "--shares", "80", "0", "20", "--even", "sex"], {"way": "last", "by": "Study Date", "even": ["Patient's Sex"]}),
    (["--each", "manufacturer"], {"way": "each", "by": "Manufacturer"}),
    (["--folds", "4", "--hold", "20"], {"folds": 4, "hold": 20}),
])  # fmt: skip
def test_command_line_and_recipe(cohort, tmp_path, options, recipe):
    parts = []
    for out in ("a", "b"):
        (tmp_path / out).mkdir()
        assert (
            main(
                [
                    "split",
                    cohort.root,
                    str(tmp_path / out),
                    *(options if out == "a" else ["--recipe", str(next((tmp_path / "a").glob("*/recipe.json")))]),
                ]
            )
            == 0
        )
        parts.append(next((tmp_path / out).glob("*/split.csv")).read_text())
    written = json.loads(next((tmp_path / "b").glob("*/recipe.json")).read_text(encoding="utf-8"))["split"]
    assert parts[0] == parts[1] and written == {"seed": 0, "even": [], **recipe} | {k: v for k, v in written.items() if k == "shares"}


@pytest.mark.parametrize("options, said", [
    (["--test", "manufacturer"], "Write --test"), (["--test", "manufacturer=GE", "--test", "sex=F"], "only of one field"), (["--hold", "20"], "needs --folds"),
])  # fmt: skip
def test_unclear_commands(cohort, tmp_path, capsys, options, said):
    assert main(["split", cohort.root, str(tmp_path), *options]) == 2
    assert said in capsys.readouterr().err


def test_nnunet_never_trains_on_the_test(tmp_path):
    from test_split import volumes

    volumes(
        tmp_path / "in",
        [(f"{s}/imagesTr/{s}_{i:03d}_0000.nii.gz", f"{s}/labelsTr/{s}_{i:03d}.nii.gz") for s in ("rome", "bonn", "oslo") for i in range(6)],
    )
    library = scan(tmp_path / "in")
    result = save_nnunet(library, library.series, [], tmp_path, plan=Plan(way="chosen", by="Folder", test=("rome",), folds=3))
    rounds = json.loads((result.folder / "splits_final.json").read_text())
    names = {kind: sorted(p.name for p in (result.folder / kind).iterdir()) for kind in ("imagesTr", "labelsTr", "imagesTs", "labelsTs")}
    assert [len(names[k]) for k in names] == [12, 12, 6, 6] and all(n.startswith("rome") for n in names["imagesTs"])
    assert len(rounds) == 3 and not any("rome" in c for r in rounds for c in r["train"] + r["val"])
    assert json.loads((result.folder / "dataset.json").read_text())["numTraining"] == 12
    each = save_nnunet(library, library.series, [], tmp_path, plan=Plan(way="each", by="Folder"))
    tested = [{c.split("_")[0] for c in r["val"]} for r in json.loads((each.folder / "splits_final.json").read_text())]
    assert sorted(map(sorted, tested)) == [["bonn"], ["oslo"], ["rome"]]
    with pytest.raises(ValueError, match="Nobody here|No scan|There is"):
        save_nnunet(library, library.series, [], tmp_path, plan=Plan(way="chosen", by="Folder", test=("paris",)))
    assert len(list(tmp_path.glob("Dataset*"))) == 2
