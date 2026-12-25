import csv

import numpy as np
import pydicom
import pytest

from PIL import Image as Pillow
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence

from scantidy.clean.codes import Coder
from scantidy.clean.dicom import clean_dicom
from scantidy.clean.header import Options, actions
from scantidy.clean.words import safe_description
from scantidy.save.private import save_without_details
from scantidy.save.sorted import plan_sorted, save_sorted
from scantidy.save.tables import cell
from scantidy.scan import scan


def files(folder):
    return sorted(p for p in folder.rglob("*") if p.is_file())


def test_equal_names_do_not_overwrite_each_other(make_scan, tmp_path):
    for i, name in enumerate(["cd1/0001.dcm", "cd2/0001.dcm", "cd3/0001.dcm"]):
        make_scan(name, z=i)
    library = scan(make_scan.folder)
    result = save_sorted(library, library.series, [], tmp_path)
    assert result.saved == 3 and len(list(result.folder.rglob("*.dcm"))) == 3
    assert (result.folder / "Scans/CT/P1/2004-01-19 Brain/001 AX T1/0003.dcm").is_file()


def test_copies_are_identical_and_listed(make_scan, tmp_path):
    source = make_scan("a")
    library = scan(make_scan.folder)
    result = save_sorted(library, library.series, [], tmp_path)
    (row,) = csv.DictReader((result.folder / "files.csv").read_text("utf-8-sig").splitlines())
    assert (result.folder / row["file"]).read_bytes() == source.read_bytes()
    assert row["original"] == str(source) and len(row["sha256"]) == 64


@pytest.mark.parametrize("patient", ["../../../escaped", "AB/12", "C:\\x", "CON", "a" * 200, ".."])
def test_patient_id_cannot_lead_out_of_the_folder(make_scan, tmp_path, patient):
    make_scan("a", PatientID=patient)
    library = scan(make_scan.folder)
    out = tmp_path / "out"
    out.mkdir()
    result = save_sorted(library, library.series, [], out)
    assert result.saved == 1
    (copy,) = [p for p in files(tmp_path) if p.suffix == ".dcm"]
    assert copy.resolve().is_relative_to(result.folder.resolve() / "Scans" / "CT")
    assert all(len(part) < 70 for _, target in plan_sorted(library.series, []) for part in target.split("/"))


def test_two_series_with_equal_names_stay_apart(make_scan):
    make_scan("a", series="1.1"), make_scan("b", series="2.2")
    folders = {t.rsplit("/", 1)[0] for _, t in plan_sorted(scan(make_scan.folder).series, [])}
    assert len(folders) == 2


def test_target_inside_the_source_is_refused(make_scan):
    make_scan("a")
    library = scan(make_scan.folder)
    with pytest.raises(ValueError, match="outside"):
        save_sorted(library, library.series, [], make_scan.folder)


def test_stopped_copy_is_marked(make_scan, tmp_path):
    for i in range(5):
        make_scan(f"{i}", z=i)
    library = scan(make_scan.folder)
    result = save_sorted(library, library.series, [], tmp_path, stop=lambda: True)
    assert result.stopped and result.folder.name.endswith("(incomplete)")


def test_formulas_are_not_run_by_spreadsheets():
    assert cell("=HYPERLINK(1)") == "'=HYPERLINK(1)" and cell("-1024") == "-1024" and cell("-1\\0.5") == "-1\\0.5"


# ---------------------------------------------------------------- without patient details

MARK = "Zxqvbnma"


def filled(vr):
    return {
        "PN": f"{MARK}^Q", "LO": MARK, "SH": MARK, "ST": MARK, "LT": MARK, "UT": MARK, "UC": MARK, "CS": MARK.upper(), "AE": MARK,
        "UR": f"http://{MARK}", "DA": "19800312", "DT": "19800312101112", "TM": "101112", "AS": "044Y", "UI": "1.2.99.4242",
    }.get(vr)  # fmt: skip


@pytest.mark.parametrize("research", [False, True])
def test_every_field_in_the_standard_is_cleaned(make_scan, research):
    """Fill every text field that the standard lists, on the top level and nested, and look for any trace."""
    from pydicom.datadict import dictionary_VR

    path = make_scan("a")
    ds = pydicom.dcmread(path)
    nested = Dataset()
    count = 0
    for tag in actions()[0]:
        try:
            vr = dictionary_VR(tag)
        except KeyError:
            continue
        if tag >> 16 in (0, 2, 4) or (value := filled(vr)) is None:
            continue
        count += 1
        for level in (ds, nested):
            level.add_new(tag, vr, value)
    ds.PatientID, ds.PatientBirthDate = MARK, "19800312"
    ds.RequestAttributesSequence = Sequence([nested])
    ds.AnatomicRegionSequence = Sequence([nested])  # not in the table: cleaned from the inside
    ds.Manufacturer = f"made for {MARK}"  # not in the table either
    block = ds.private_block(0x0029, "SECRET", create=True)
    block.add_new(1, "LO", MARK)
    ds.preamble = MARK.encode().ljust(128, b"\0")
    ds.save_as(path)
    assert count > 300

    data, _ = clean_dicom(str(path), Coder(b"k" * 32), Options(research=research))
    assert MARK.encode().lower() not in data.lower()
    assert b"1.2.99.4242" not in data and b"SECRET" not in data
    header = data[: -128 * 128 * 2]
    assert b"19800312" not in header


def test_pixels_and_geometry_survive(make_scan):
    path = make_scan("a", z=7.5)
    before = pydicom.dcmread(path)
    data, cleaned = clean_dicom(str(path), Coder(b"k" * 32), Options())
    path.write_bytes(data)
    after = pydicom.dcmread(path)
    assert np.array_equal(before.pixel_array, after.pixel_array)
    for key in ("ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing", "RescaleSlope", "RescaleIntercept", "KVP"):
        assert before.get(key) == after.get(key)
    assert after.PatientIdentityRemoved == "YES" and after.PatientID == cleaned.code
    assert not after.get("StudyDate") and "SeriesDescription" not in after


def test_ids_stay_linked_and_time_between_visits_is_kept(make_scan):
    coder, out = Coder(b"k" * 32), []
    for name, day in (("a", "20240101"), ("b", "20240301")):
        path = make_scan(name, StudyDate=day, FrameOfReferenceUID="1.2.3.4", PatientAge="093Y")
        path.write_bytes(clean_dicom(str(path), coder, Options(research=True))[0])
        out.append(pydicom.dcmread(path))
    a, b = out
    assert a.FrameOfReferenceUID == b.FrameOfReferenceUID != "1.2.3.4" and a.SOPInstanceUID != b.SOPInstanceUID
    from datetime import datetime

    first, second = (datetime.strptime(d.StudyDate, "%Y%m%d") for d in out)
    assert (second - first).days == 60 and a.StudyDate != "20240101"
    assert a.PatientAge == "090Y" and a.SeriesDescription == "AX T1"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("AX T1 POST Kowalski 1980", "AX T1 POST"),
        ("CT chest abdomen pelvis - 55F Dr. Smith", "CT chest abdomen pelvis"),  # the example in the standard
        ("t2_flair_tra_3mm", "t2 flair tra 3mm"),
        ("Dr. Hand", ""),
        ("Head 12.03.80", "Head"),
    ],
)
def test_descriptions_keep_only_safe_words(text, expected):
    assert safe_description(text) == expected


def test_reports_are_held_back(make_scan, tmp_path):
    make_scan("ok", series="1.1")
    make_scan("sr", series="4.4", Modality="SR")
    library = scan(make_scan.folder)
    result = save_without_details(library, library.series, [], tmp_path)
    assert result.saved == 1 and "free text" in result.held_back[0][1]


def test_nothing_in_the_copy_names_the_patient(make_scan, make_photo, tmp_path):
    make_scan("Kowalska/Kowalska Anna.dcm")
    make_photo("Kowalska/party.jpg")
    library = scan(make_scan.folder)
    result = save_without_details(library, library.series, library.photos, tmp_path)
    assert result.saved == 2
    for path in files(result.folder):
        assert "kowalska" not in str(path.relative_to(result.folder)).lower()
        assert b"kowalska" not in path.read_bytes().lower()
    assert "Kowalska" in result.link_table.read_text(encoding="utf-8-sig")
    assert result.folder not in result.link_table.parents


@pytest.mark.parametrize("suffix", [".jpg", ".png", ".tiff", ".webp"])
def test_photo_loses_details_but_no_pixels(make_photo, tmp_path, suffix):
    source = make_photo(f"a{suffix}")
    if suffix == ".jpg":  # phones append a video with its own location
        source.write_bytes(source.read_bytes() + b"ftypmp42 +41.8902+012.4922/")
    before = np.array(Pillow.open(source))
    library = scan(make_photo.folder)
    result = save_without_details(library, [], library.photos, tmp_path)
    (clean,) = (result.folder / "Photos").iterdir()
    data = clean.read_bytes()
    assert not any(secret in data for secret in (b"Canon", b"Nowak", b"2024", b"+41.89"))
    assert not Pillow.open(clean).getexif().get_ifd(0x8825)
    assert np.array_equal(before, np.array(Pillow.open(clean)))


def test_photo_stays_upright(tmp_path):
    from scantidy.clean.photo import clean_jpeg

    exif = Pillow.Exif()
    exif[0x0112], exif[0x010F] = 6, "Canon"
    path = tmp_path / "a.jpg"
    Pillow.new("RGB", (40, 20)).save(path, exif=exif)
    path.write_bytes(clean_jpeg(path.read_bytes()))
    assert dict(Pillow.open(path).getexif()) == {0x0112: 6}


def test_old_function_names_still_work(make_scan, tmp_path):
    from scantidy import dicom_metadata as old

    path = make_scan("a")
    assert {"Patient", "Modality", "img_min", "img_std"} <= old.extract_dicom_meta_data(str(path)).keys()
    folder = old.categorize_dicom_by_modality_and_patient(str(make_scan.folder), str(tmp_path / "other"))
    assert old.generate_report_for_folders(str(folder)).is_file()


@pytest.mark.parametrize(
    "creator, group, element, value", [("SIEMENS MR HEADER", 0x19, 0x0C, "1000"), ("GEMS_PARM_01", 0x43, 0x39, [1000001000, 8, 0, 0])]
)
def test_diffusion_weighting_survives_the_removal_of_private_fields(make_scan, creator, group, element, value):
    path = make_scan("a")
    ds = pydicom.dcmread(path)
    block = ds.private_block(group, creator, create=True)
    block.add_new(element, "IS", value)
    block.add_new(0x01, "LO", "Kowalska")
    ds.save_as(path)
    data, _ = clean_dicom(str(path), Coder(b"k" * 32), Options())
    path.write_bytes(data)
    after = pydicom.dcmread(path)
    assert after.DiffusionBValue == 1000 and not [e for e in after if e.tag.is_private]


def test_what_is_left_out_is_listed(make_scan, tmp_path):
    import shutil

    path = make_scan("a", z=1, number=1)
    shutil.copy(path, make_scan.folder / "b")
    changed = pydicom.dcmread(path)
    changed.InstanceNumber = 2  # same ID and pixels, but not the same file: it must be kept
    changed.save_as(make_scan.folder / "c")
    library = scan(make_scan.folder)
    result = save_sorted(library, library.series, [], tmp_path)
    assert result.saved == 2 and len(result.left_out) == 1
    assert str(make_scan.folder / "b") in (result.folder / "left out.csv").read_text(encoding="utf-8-sig")


def test_a_file_with_one_flipped_bit_is_not_a_copy(make_scan, tmp_path):
    data = bytearray(make_scan("a").read_bytes())
    data[-100] ^= 0xFF
    (make_scan.folder / "b").write_bytes(data)
    library = scan(make_scan.folder)
    result = save_sorted(library, library.series, [], tmp_path)
    assert result.saved == 2 and not result.left_out
    shared = save_without_details(library, library.series, [], tmp_path)
    assert shared.saved == 1 and "Differs" in shared.held_back[0][1]


def test_full_disk_leaves_no_half_file(make_scan, tmp_path, monkeypatch):
    make_scan("a")
    library = scan(make_scan.folder)

    def full(*_):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("scantidy.save.files.shutil.copystat", full)
    result = save_sorted(library, library.series, [], tmp_path)
    assert result.saved == 0 and result.failed and not list(result.folder.rglob("*.dcm"))


@pytest.mark.parametrize("research", [False, True])
def test_dates_and_names_missing_from_the_standards_table(make_scan, research):
    from pydicom.datadict import DicomDictionary

    from scantidy.clean.header import action_for

    path = make_scan("a")
    ds = pydicom.dcmread(path)
    count = 0
    for tag, (vr, _, _, _, keyword) in DicomDictionary.items():
        if keyword and vr in ("DA", "DT", "PN") and not (tag >> 16) % 2 and tag >> 16 not in (0, 2, 4) and not action_for(tag):
            setattr(ds, keyword, {"DA": "19800312", "DT": "19800312101112", "PN": "Nobody^Known"}[vr])
            count += 1
    ds.PatientName = "Li^Wu"
    ds.ManufacturerModelName, ds.ImageType = "Scanner of WU, LI", ["ORIGINAL", "LI WU"]
    ds.save_as(path)
    data, _ = clean_dicom(str(path), Coder(b"k" * 32), Options(research=research))
    assert count > 10
    assert not any(trace in data for trace in (b"19800312", b"Nobody", b"WU, LI", b"LI WU")) and b"ORIGINAL" in data
