"""DICOM series become volumes that lie where the patient lay. Checked by position, not only by content."""

import json

import numpy as np
import pytest
import SimpleITK as sitk

from scantidy.clean.header import Options
from scantidy.read.build import build
from scantidy.read.nifti import Header, make_nifti
from scantidy.read.volumes import data_file, load_slice, load_volume
from scantidy.save.sorted import save_sorted
from scantidy.save.volumes import save_volumes
from scantidy.scan import scan

NO_FACES = Options(research=True, hide_faces=False)


def series_of(folder):
    (series,) = [s for s in scan(folder).series if s.modality != "SEG"]
    return series


def value_at(volume, right, front, head):
    i, j, k, _ = np.round(np.linalg.inv(volume.affine) @ (right, front, head, 1)).astype(int)
    return volume.voxels[i, j, k]


@pytest.mark.parametrize("backwards", [False, True])
def test_every_voxel_lies_where_the_pixel_was(make_scan, backwards):
    pictures = {z: np.random.default_rng(z).integers(0, 2000, (128, 128), np.int16) for z in range(6)}
    for z, pixels in pictures.items():
        make_scan(f"{z}", z=3.0 * z - 7, number=6 - z if backwards else z + 1, pixels=pixels, PixelSpacing=[0.5, 0.8])
    (volume,) = build(series_of(make_scan.folder))
    assert volume.voxels.shape == (128, 128, 6) and np.allclose(volume.zooms[:3], (0.8, 0.5, 3))
    # DICOM: column 30 lies 24 mm to the left, row 50 lies 25 mm to the back. NIfTI counts to the right and front.
    assert value_at(volume, -24, -25, 3 * 4 - 7) == pictures[4][50, 30] - 1024


def test_missing_and_uneven_slices_are_refused(make_scan):
    for z in (0, 1, 2, 4, 5):
        make_scan(f"{z}", z=z)
    with pytest.raises(ValueError, match="evenly spaced"):
        build(series_of(make_scan.folder))


def test_time_points_become_the_fourth_axis(make_scan):
    for t in range(3):
        for z in range(4):
            make_scan(f"{t}-{z}", z=z, number=t * 4 + z + 1, pixels=np.full((128, 128), 100 * t + z, np.int16), RepetitionTime=2000)
    (volume,) = build(series_of(make_scan.folder))
    assert volume.voxels.shape == (128, 128, 4, 3) and volume.seconds == 2
    assert (volume.voxels[0, 0] + 1024).tolist() == [[z + 100 * t for t in range(3)] for z in range(4)]


def test_an_incomplete_time_point_is_refused(make_scan):
    for t in range(2):
        for z in range(4 - t):
            make_scan(f"{t}-{z}", z=z, number=t * 4 + z + 1)
    with pytest.raises(ValueError, match="fewer images"):
        build(series_of(make_scan.folder))


def test_echoes_become_volumes_of_their_own(make_scan):
    for echo in (10, 80):
        for z in range(4):
            make_scan(f"{echo}-{z}", z=z, number=echo + z, Modality="MR", EchoTime=echo)
    assert [v.voxels.shape for v in build(series_of(make_scan.folder))] == [(128, 128, 4)] * 2


def test_saved_volumes_open_in_itk_at_the_same_place(make_scan, tmp_path):
    for z in range(12):
        make_scan(f"{z}", z=2.0 * z, number=z + 1, PatientID="Kowalska-1980", SeriesDescription="Chest Kowalska", BodyPartExamined="CHEST")
    (tmp_path / "out").mkdir()
    library = scan(make_scan.folder)
    result = save_volumes(library, library.series, [], tmp_path / "out", NO_FACES)
    (file,) = result.folder.rglob("*.nii.gz")
    image = sitk.ReadImage(str(file))
    assert image.GetSize() == (128, 128, 12) and np.allclose(image.GetOrigin(), (0, 0, 0)) and image.GetSpacing()[2] == 2
    assert np.allclose(image.GetDirection(), np.eye(3).ravel())
    texts = "".join(p.read_text("utf-8-sig") for p in result.folder.glob("*.csv")) + str(file)
    assert "owalska" not in texts and "1980" not in texts and "Chest" in file.name


def test_a_series_that_cannot_become_a_volume_is_named_with_the_reason(make_scan, tmp_path):
    for z in (0, 1, 2, 4, 5):
        make_scan(f"{z}", z=z)
    (tmp_path / "out").mkdir()
    library = scan(make_scan.folder)
    result = save_volumes(library, library.series, [], tmp_path / "out", NO_FACES)
    assert result.saved == 0 and "evenly spaced" in result.held_back[0][1]


# ---- files that already are volumes


def make_image():
    voxels = np.arange(6 * 8 * 10, dtype=np.int16).reshape(10, 8, 6)
    image = sitk.GetImageFromArray(voxels)
    image.SetSpacing((1.0, 2.0, 3.0)), image.SetOrigin((-5.0, 7.0, 9.0)), image.SetDirection((0, 0, 1, 1, 0, 0, 0, 1, 0))
    return image


@pytest.mark.parametrize("ending", [".nii", ".nii.gz", ".nrrd", ".mha", ".mhd", ".nhdr"])
def test_all_formats_look_the_same(tmp_path, ending):
    path = tmp_path / "in" / f"case{ending}"
    path.parent.mkdir()
    image = make_image()
    image.SetMetaData("PatientName", "Kowalska")
    sitk.WriteImage(image, str(path))
    (series,) = scan(path.parent).series
    voxels, grid = load_volume(str(path))
    assert voxels.shape[:3] == (6, 8, 10)
    lps = np.diag([-1, -1, 1, 1]) @ grid.affine
    assert np.allclose(lps[:3, 3], (-5, 7, 9)) and np.allclose(lps[:3, 1], [0, 0, 2]) and series.is_volume
    assert load_slice(str(path), 0)[0].shape == (int(series.get("Rows")), int(series.get("Columns")))

    for kind in ("a", "b"):
        (tmp_path / kind).mkdir()
    library = scan(path.parent)
    copy = save_sorted(library, library.series, [], tmp_path / "a")
    assert len(scan(copy.folder).series) == 1 and not scan(copy.folder).unreadable
    result = save_volumes(library, library.series, [], tmp_path / "b", NO_FACES)
    (file,) = result.folder.rglob("*.nii.gz")
    assert np.array_equal(sitk.GetArrayFromImage(sitk.ReadImage(str(file))), sitk.GetArrayFromImage(image))


def test_the_data_file_of_a_header_is_found(tmp_path):
    sitk.WriteImage(make_image(), str(tmp_path / "x.mhd"))
    assert data_file(str(tmp_path / "x.mhd")).endswith("x.raw") and data_file(str(tmp_path / "x.nrrd")) == ""


def test_written_nifti_has_the_same_place_and_values():
    affine = np.array([[0, 0, -2, 5], [1, 0, 0, -7], [0, 3, 0, 9], [0, 0, 0, 1.0]])
    voxels = np.random.default_rng(0).normal(size=(4, 5, 6)).astype(np.float32)
    data = make_nifti(voxels, affine)
    header = Header(data)
    assert header.shape == (4, 5, 6) and np.allclose(header.affine, affine)
    assert np.array_equal(np.frombuffer(data, "<f4", 120, header.offset).reshape(4, 5, 6, order="F"), voxels)


def test_labels_json_is_what_nnunet_reads(tmp_path):
    voxels, label = np.random.default_rng(0).integers(0, 99, (20, 20, 12), np.int16), np.zeros((20, 20, 12), np.uint8)
    label[3:6, 3:6, 3:6] = 1
    folder = tmp_path / "in" / "case_01"
    folder.mkdir(parents=True), (tmp_path / "out").mkdir()
    (folder / "case_01_t1.nii").write_bytes(make_nifti(voxels, np.eye(4)))
    (folder / "case_01_seg.nii").write_bytes(make_nifti(label, np.eye(4)))
    library = scan(tmp_path / "in")
    result = save_volumes(library, library.series, [], tmp_path / "out", NO_FACES)
    (names,) = result.folder.rglob("*.json")
    assert json.loads(names.read_text()) == {"labels": {"background": 0, "Label 1": 1}}
    mask = names.with_name(names.stem + ".nii.gz")
    assert np.array_equal(sitk.GetArrayFromImage(sitk.ReadImage(str(mask))).transpose(2, 1, 0), label)
