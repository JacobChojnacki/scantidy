import csv

from scantidy.main import main


def test_check_ends_with_1_when_there_are_problems(make_scan, capsys):
    for z in (0, 1, 2, 3):
        make_scan(f"{z}", z=z)
    assert main(["check", str(make_scan.folder)]) == 0
    make_scan("9", z=9)
    assert main(["check", str(make_scan.folder)]) == 1
    assert "5 slices missing" in capsys.readouterr().out


def test_tables(make_scan, make_photo, tmp_path):
    make_scan("a"), make_photo("b.jpg")
    source, out = str(make_scan.folder), tmp_path / "t.csv"

    def read():
        return list(csv.DictReader(open(out, encoding="utf-8-sig")))

    assert main(["table", source, str(out)]) == 0 and read()[0]["patient"] == "P1"
    assert main(["table", source, str(out), "--images", "--statistics"]) == 0
    assert read()[0]["Modality"] == "CT" and float(read()[0]["img_std"]) > 0
    assert main(["table", source, str(out), "--photos"]) == 0 and read()[0]["camera"] == "Canon EOS R5"


def test_find_limits_what_is_copied(make_scan, tmp_path):
    make_scan("a", series="1.1", Modality="CT"), make_scan("b", series="2.2", Modality="MR", SeriesDescription="FLAIR")
    assert main(["copy", str(make_scan.folder), str(tmp_path), "--find", "mr flair"]) == 0
    assert len(list(tmp_path.glob("scantidy copy*/**/*.dcm"))) == 1


def test_errors_are_one_line(tmp_path, capsys):
    assert main(["check", str(tmp_path / "none")]) == 2
    assert capsys.readouterr().err.count("\n") == 1
