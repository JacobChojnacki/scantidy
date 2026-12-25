"""Choosing scans by any field of DICOM."""

import csv

import numpy as np
import pydicom
import pytest

from scantidy.fields import Field, as_number, fields_here, find_field, read_field, show_value, values_here
from scantidy.main import main
from scantidy.scan import scan
from scantidy.settings import read_choice


@pytest.fixture
def clinic(make_scan):
    """Three patients. The tube current of the first changes from slice to slice; the last has no echo time at all."""
    for z in range(8):
        make_scan(f"a/{z}", z=z, series="1.1", StudyInstanceUID="1.1", PatientID="A", EchoTime="93.0", PatientAge="045Y", PatientSex="F",
                  XRayTubeCurrent=100 + 20 * (z == 1) + 5 * (z == 7), StudyDate="20240517")  # fmt: skip
    make_scan("b", series="1.2", StudyInstanceUID="1.2", PatientID="B", EchoTime="30", PatientAge="006M", PatientSex="M", XRayTubeCurrent=300,
              StudyDate="20231231")  # fmt: skip
    make_scan(
        "c",
        series="1.3",
        StudyInstanceUID="1.3",
        PatientID="C",
        PatientSex="F",
        PatientAge=None,
        XRayTubeCurrent=None,
        StudyDate="20250101",
    )
    return scan(make_scan.folder)


@pytest.mark.parametrize("asked, patients", [
    ("EchoTime=80..120", "A"), ("echo time=93", "A"), ("0018,0081=..93", "AB"), ("(0018,0081)=30..", "AB"), ("EchoTime=none", "C"),
    ("PatientAge=18..", "A"), ("PatientAge=..1", "B"), ("PatientSex=F", "AC"), ("XRayTubeCurrent=120", "A"), ("XRayTubeCurrent=115..200", "A"),
    ("StudyDate=2024", ""), ("StudyDate=2024..", "AC"), ("StudyDate=2024..2024", "A"), ("StudyDate=2023-12..2024-05", "AB"),
    ("StudyDate=2024-05-17", "A"),
])  # fmt: skip
def test_scans_are_found(clinic, asked, patients):
    if not patients:
        with pytest.raises(ValueError, match="No scan here has"):
            read_choice([asked], clinic.series, clinic)
        return
    chosen = read_choice([asked], clinic.series, clinic).pick(clinic.series, clinic)
    assert "".join(sorted(s.patient for s in chosen)) == patients


@pytest.mark.parametrize("asked, answer", [
    ("EchoTme=3", "Did you mean EchoTime"), ("Nonsense123=3", "Neither DICOM nor a table"), ("PixelData=1", "single value"), ("EchoTime=80..x", "not a number"),
    ("PatientSex=1..2", "holds words"), ("StudyDate=5..6", "not a date"), ("EchoTime=77", "There is: 30, 93, not stored"),
])  # fmt: skip
def test_mistakes_are_explained(clinic, asked, answer):
    with pytest.raises(ValueError, match=answer):
        read_choice([asked], clinic.series, clinic)


def test_fields_and_settings_together(clinic, tmp_path):
    assert main(["table", clinic.root, str(tmp_path / "x.csv"), "--patients", "--with", "PatientSex=F", "--with", "voltage=100..130"]) == 0
    with open(tmp_path / "x.csv", encoding="utf-8-sig") as stream:
        assert [r["patient"] for r in csv.DictReader(stream)] == ["A", "C"]


def test_list_of_fields(clinic, capsys):
    found = {f.title: values for f, values in fields_here(clinic)}
    assert found["Echo Time"] == ["30", "93"] and found["Patient's Age"] == ["6 months", "45 years"]
    assert "Pixel Data" not in found and "SOP Instance UID" not in found
    assert main(["fields", clinic.root]) == 0
    assert any(line.split() == ["EchoTime", "30,", "93"] for line in capsys.readouterr().out.splitlines())


def test_values_are_counted_in_patients_and_read_once(clinic, monkeypatch):
    echo = read_field(clinic, find_field("EchoTime"))
    assert values_here(echo, clinic.series, clinic) == [("30", 1), ("93", 1), ("", 1)]
    monkeypatch.setattr("scantidy.fields.open_header", None)
    assert read_field(clinic, find_field("echotime")).found == echo.found


def nested(path, private=False):
    """Newer files keep the settings inside sequences. The private field before them is broken."""
    ds = pydicom.dcmread(path)
    del ds.KVP
    details, shared = pydicom.Dataset(), pydicom.Dataset()
    details.ExposureTimeInms = 512.5
    shared.CTExposureSequence = [details]
    ds.SharedFunctionalGroupsSequence = [shared]
    ds.ReferencedImageSequence = [pydicom.Dataset()]
    ds.ReferencedImageSequence[0].FlipAngle = 9
    ds.add_new(0x00190010, "LO", "SOMEBODY")
    ds.add_new(0x00191001, "FD", 1.0)
    ds.add_new(0x0019100C, "IS", "1000")
    ds.save_as(path)
    data = path.read_bytes()
    at = data.index(b"\x19\x00\x01\x10FD") + 6
    path.write_bytes(data[:at] + b"\x04\x00" + b"0.15" + data[at + 10 :])  # half a number


def test_fields_inside_sequences_and_private_ones(make_scan):
    nested(make_scan("a"))
    library = scan(make_scan.folder)
    for asked in ("ExposureTimeInms=500..", "0019,100C=1000"):
        assert len(read_choice([asked], library.series, library).pick(library.series, library)) == 1
    with pytest.raises(ValueError, match="not stored"):  # a field of another image is not a field of this one
        read_choice(["FlipAngle=9"], library.series, library)


def test_a_segmentation_follows_its_scan_and_a_volume_says_nothing(clinic):
    echo = read_field(clinic, find_field("EchoTime"))
    echo.limit("80", "120")
    scan_a = next(s for s in clinic.series if s.patient == "A")
    mask = type(scan_a)("9", [clinic.series[-1].first], scan=scan_a)
    assert echo.fits(mask)
    assert not Field(echo.tag, "", "DS", {}, {""}).fits(scan_a)


@pytest.mark.parametrize("raw, vr, shown", [("93.0", "DS", "93"), ("0.5\\0.5", "DS", "0.5 x 0.5"), ("045Y", "AS", "45 years"), ("20240517", "DA", "2024-05-17"),
                                            ("***", "DA", "***"), ("Kowalska^Anna", "PN", "Kowalska Anna"), ("", "DS", "")])  # fmt: skip
def test_values_in_plain_words(raw, vr, shown):
    assert show_value(raw, vr) == shown


@pytest.mark.parametrize(
    "shown, number", [("45 years", 45), ("6 months", 0.5), ("2024-05-17", 20240517), ("-1.5", -1.5), ("1e-05", 1e-05), ("STANDARD", None)]
)
def test_numbers_in_values(shown, number):
    assert as_number(shown) == (number if number is None else pytest.approx(number))


@pytest.mark.parametrize("low, high, vr, words", [("80", "120", "DS", "80 to 120"), ("1,5", "", "DS", "1.5 or more"), ("", "18", "AS", "18 years or less"),
                                                 ("2024", "2024-05", "DA", "2024 to 2024-05")])  # fmt: skip
def test_a_range_in_words(low, high, vr, words):
    field = Field(pydicom.tag.Tag(0x00180081), "Echo Time", vr)
    field.limit(low, high)
    assert field.wanted() == words


def test_pixels_do_not_matter(make_scan):
    make_scan("a", pixels=np.zeros((128, 128), np.int16), EchoTime="5")
    library = scan(make_scan.folder)
    assert values_here(read_field(library, find_field("EchoTime")), library.series, library) == [("5", 1)]
