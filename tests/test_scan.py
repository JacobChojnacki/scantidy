import os
import shutil

import pytest

from scantidy.model import matches
from scantidy.scan import scan


def codes(found):
    return {f.code for f in found.findings}


def one_series(make_scan):
    (series,) = scan(make_scan.folder).series
    return series


def test_type_comes_from_content_not_from_the_name(make_scan, make_photo):
    make_scan("IM0001", z=0)  # typical for hospital CDs
    make_scan("UPPER.DCM", z=1)
    make_scan("looks_like.jpg", z=2)
    make_photo("photo_without_extension.jpg").rename(make_photo.folder / "photo")
    (make_photo.folder / "notes.txt").write_text("hello")
    (make_photo.folder / "fake.dcm").write_text("not a scan")
    library = scan(make_scan.folder)
    assert len(library.series[0].images) == 3
    assert len(library.photos) == 1
    assert library.other_files == 2


def test_slices_are_ordered_by_position_not_by_name_or_number(make_scan):
    for name, z, number in [("a", 5, 1), ("b", 0, 9), ("c", 2.5, 4)]:
        make_scan(name, z=z, number=number)
    assert [i.path[-1] for i in one_series(make_scan).images] == ["b", "c", "a"]


def test_missing_slices_are_counted(make_scan):
    for z in (0, 1, 2, 3, 6, 7, 8, 9, 10, 12):  # 4, 5 and 11 are missing
        make_scan(f"{z}", z=z)
    series = one_series(make_scan)
    assert [f.text for f in series.findings if f.code == "gap"] == ["3 slices missing in 2 places."]


def test_complete_series_has_no_findings(make_scan):
    for z in range(8):
        make_scan(f"{z}", z=z * 0.625)
    assert one_series(make_scan).findings == []


def test_tilted_series_is_measured_along_its_own_axis(make_scan):
    tilt = [1, 0, 0, 0, 0.8, 0.6]
    for i in (0, 1, 2, 3, 5, 6, 7):
        make_scan(f"{i}", ImageOrientationPatient=tilt, ImagePositionPatient=[0, -0.6 * i, 0.8 * i])
    assert "gap" in codes(one_series(make_scan))


def test_several_volumes_in_one_series(make_scan):
    for t in range(3):
        for z in range(5):
            make_scan(f"{t}-{z}", z=z, number=t * 5 + z)
    series = one_series(make_scan)
    assert "incomplete" not in codes(series) and [i.number for i in series.images] == list(range(15))
    series.images[7].path and (make_scan.folder / "1-2").unlink()
    assert "incomplete" in codes(one_series(make_scan))


def test_file_cut_short_is_found_without_decoding(make_scan):
    path = make_scan("a")
    path.write_bytes(path.read_bytes()[:-9000])
    assert "damaged" in codes(one_series(make_scan))


def test_copies_of_a_file_are_set_aside(make_scan):
    shutil.copy(make_scan("a"), make_scan.folder / "a copy")
    series = one_series(make_scan)
    assert len(series.images) == 1 and len(series.copies) == 1


def test_same_images_under_two_patients(make_scan):
    import numpy as np

    pixels = [np.random.default_rng(i).integers(0, 999, (128, 128), np.int16) for i in range(4)]
    for i, p in enumerate(pixels):
        make_scan(f"a{i}", z=i, pixels=p, series="1.1", PatientID="A", PatientName="X")
        make_scan(f"b{i}", z=i, pixels=p, series="2.2", PatientID="B", PatientName="Y")
    assert all("same-other-patient" in codes(s) for s in scan(make_scan.folder).series)


def test_blank_images_are_not_called_duplicates(make_scan):
    import numpy as np

    blank = np.zeros((128, 128), np.int16)
    make_scan("a", pixels=blank, series="1.1", PatientID="A")
    make_scan("b", pixels=blank, series="2.2", PatientID="B")
    assert not any("same-other-patient" in codes(s) for s in scan(make_scan.folder).series)


def test_patient_mistakes(make_scan):
    make_scan("a", series="1.1", PatientID="A", PatientSex="F")
    make_scan("b", series="2.2", PatientID="A", PatientSex="M")
    make_scan("c", series="3.3", PatientID="C")
    library = scan(make_scan.folder)
    found = {s.uid: codes(s) for s in library.series}
    assert "patient-mix" in found["1.1"]
    assert "two-ids" in found["3.3"]


def test_body_part_that_contradicts_the_description(make_scan):
    make_scan("a", BodyPartExamined="ABDOMEN", SeriesDescription="AX T1 brain")
    assert "body-part" in codes(one_series(make_scan))


def test_photo_details(make_photo):
    make_photo("a.jpg")
    (photo,) = scan(make_photo.folder).photos
    assert (photo.camera, photo.taken, photo.info["Exposure"]) == ("Canon EOS R5", "2024-05-17T10:20:30", "1/250 s")
    assert (round(photo.latitude, 2), round(photo.longitude, 2)) == (41.89, 12.49)
    assert matches(photo.search_text(), "canon may 2024")


def test_photo_findings(make_photo):
    make_photo("none.jpg", taken=None, gps=False)
    make_photo("future.jpg", taken="2099:01:01 10:00:00", gps=False, color="blue")
    make_photo("sub/original.jpg", gps=False)
    shutil.copy(make_photo.folder / "sub/original.jpg", make_photo.folder / "sub/original (1).jpg")
    found = {os.path.basename(p.path): codes(p) for p in scan(make_photo.folder).photos}
    assert found["none.jpg"] == {"no-date"}
    assert found["future.jpg"] == {"wrong-date"}
    assert found["original.jpg"] == set() and found["original (1).jpg"] == {"copy"}


def test_second_scan_reads_only_what_changed(make_scan):
    for i in range(3):
        make_scan(f"{i}", z=i)
    assert scan(make_scan.folder).reused == 0
    make_scan("3", z=3)
    (make_scan.folder / "0").unlink()
    again = scan(make_scan.folder)
    assert again.reused == 2 and len(again.series[0].images) == 3


def test_scan_does_not_touch_the_folder(make_scan, make_photo):
    make_scan("a"), make_photo("b.jpg")
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in make_scan.folder.rglob("*")}
    scan(make_scan.folder)
    assert before == {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in make_scan.folder.rglob("*")}


def test_many_files_use_worker_processes(make_scan, monkeypatch):
    for i in range(20):
        make_scan(f"{i}", z=i)
    monkeypatch.setattr("scantidy.scan.WORTH_WORKERS", 10)
    monkeypatch.setattr("scantidy.scan.BATCH", 4)
    assert len(one_series(make_scan).images) == 20


def test_missing_folder_is_an_error():
    with pytest.raises(NotADirectoryError):
        scan("/no/such/folder")


def test_missing_ends(make_scan):
    for z in range(5, 20):  # numbered 1 to 20, the first five were lost
        make_scan(f"a{z}", z=z, number=z + 1)
    assert [f.text for f in one_series(make_scan).findings] == ["The numbering starts at 6: the first 5 slices may be missing."]


def test_shorter_than_the_sister_series(make_scan):
    for z in range(20):
        make_scan(f"a{z}", z=z, number=z + 1, series="1.1", SeriesDescription="T1")
        if z < 16:
            make_scan(f"b{z}", z=z, number=z + 1, series="2.2", SeriesDescription="FLAIR")
    found = {s.name: codes(s) for s in scan(make_scan.folder).series}
    assert found == {"T1": set(), "FLAIR": {"ends"}}


def test_gap_inside_one_multiframe_file(make_scan):
    import pydicom

    from pydicom.dataset import Dataset
    from pydicom.sequence import Sequence

    path = make_scan("a", ImagePositionPatient=None, ImageOrientationPatient=None, PixelSpacing=None)
    ds = pydicom.dcmread(path)
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4.1"

    def inside(**fields):
        item = Dataset()
        for key, value in fields.items():
            setattr(item, key, value)
        return Sequence([item])

    places = [z for z in range(12) if z not in (4, 5)]
    ds.NumberOfFrames = len(places)
    ds.PixelData = ds.PixelData * len(places)
    shared = inside(
        PixelMeasuresSequence=inside(PixelSpacing=[1, 1], SliceThickness=2),
        PlaneOrientationSequence=inside(ImageOrientationPatient=[1, 0, 0, 0, 1, 0]),
    )
    ds.SharedFunctionalGroupsSequence = shared
    frames = [inside(PlanePositionSequence=inside(ImagePositionPatient=[0, 0, 2 * z]))[0] for z in places]
    ds.PerFrameFunctionalGroupsSequence = Sequence(frames)
    ds.save_as(path)
    series = one_series(make_scan)
    assert "2 slices missing in 1 place." in [f.text for f in series.findings] and series.get("PixelSpacing") == "1.0\\1.0"


def test_letters_in_a_number_field_do_not_stop_anything(make_scan):
    """Seen in a public test file: NumberOfFrames was written as 1A."""
    path = make_scan("odd", NumberOfFrames=11)
    data = path.read_bytes()
    assert data.count(b"IS\x02\x0011") == 1
    path.write_bytes(data.replace(b"IS\x02\x0011", b"IS\x02\x001A"))
    (series,) = scan(make_scan.folder).series
    assert series.frames == 1 and series.get("Rows") == "128"


def test_what_was_remembered_under_the_old_name_is_kept(tmp_path, monkeypatch):
    from scantidy.read import cache

    monkeypatch.delenv("SCANTIDY_HOME")
    monkeypatch.setattr(cache.platformdirs, "user_data_dir", lambda name, appauthor: str(tmp_path / name))
    (tmp_path / "clapeg").mkdir()
    (tmp_path / "clapeg" / "default.key").write_bytes(b"k" * 32)
    assert (cache.cache_folder() / "default.key").exists() and not (tmp_path / "clapeg").exists()
