"""The same scan and the same segmentation in every format: equal values, equal place, and names that 3D Slicer finds."""

import json

import numpy as np
import pytest
import SimpleITK as sitk

from scantidy.clean.header import Options
from scantidy.main import main
from scantidy.read.build import Volume
from scantidy.read.labels import structures_of
from scantidy.read.nifti import make_nifti
from scantidy.read.volumes import load_volume, read_volume
from scantidy.save.formats import FORMATS, orientation_of, read_format, read_orientation, turned, write_volume
from scantidy.save.volumes import save_volumes
from scantidy.scan import scan

FILES = [ending for ending in FORMATS if ending != ".npz"]
TURNED = np.array([[0, 0, -2.5, 40], [0.75, 0, 0, -70], [0, 0.75, 0, 9], [0, 0, 0, 1]])  # sagittal slices


def volume_of(kind="i2", affine=TURNED):
    return Volume(np.asfortranarray(np.random.default_rng(0).integers(0, 100, (7, 6, 5)).astype(kind)), affine)


@pytest.mark.parametrize("ending", FILES)
@pytest.mark.parametrize("kind", ["u1", "i2", "u2", "i4", "f4", ">i2"])
def test_values_and_place_stay(tmp_path, ending, kind):
    volume = volume_of(kind)
    path = write_volume(str(tmp_path / "a" / "x"), ending, volume.voxels, volume)
    voxels, grid = load_volume(str(path))
    assert path.name == f"x{ending}" and np.array_equal(voxels, volume.voxels) and voxels.dtype == np.dtype(kind).newbyteorder("=")
    assert np.allclose(grid.affine, TURNED, atol=1e-5) and np.allclose(grid.zooms, (0.75, 0.75, 2.5))


def test_itk_sees_the_same_in_all(tmp_path):
    volume = volume_of()
    images = [sitk.ReadImage(str(write_volume(str(tmp_path / "x"), e, volume.voxels, volume))) for e in FILES]
    for image in images:
        assert np.array_equal(sitk.GetArrayFromImage(image), volume.voxels.T)
        for point in ((0, 0, 0), (6, 5, 4)):
            right, front, head, _ = TURNED @ (*point, 1)
            assert np.allclose(image.TransformIndexToPhysicalPoint(point), (-right, -front, head), atol=1e-4)


def test_numpy_holds_voxels_and_place(tmp_path):
    volume = volume_of("f4")
    with np.load(write_volume(str(tmp_path / "x"), ".npz", volume.voxels, volume)) as saved:
        assert np.array_equal(saved["voxels"], volume.voxels) and np.array_equal(saved["affine"], TURNED)
        assert np.allclose(saved["spacing"], (0.75, 0.75, 2.5))


@pytest.mark.parametrize("ending", FILES)
def test_a_tilted_gantry_is_never_straightened_in_silence(tmp_path, ending):
    tilted = np.array([[1, 0, 0, 0], [0, 1, 0.8, 0], [0, 0, 3, 0], [0, 0, 0, 1.0]])
    volume = volume_of(affine=tilted)
    if ending in (".nrrd", ".mha"):
        with pytest.raises(ValueError, match="tilted"):
            write_volume(str(tmp_path / "x"), ending, volume.voxels, volume)
        assert not list(tmp_path.iterdir())
    else:
        assert np.allclose(load_volume(str(write_volume(str(tmp_path / "x"), ending, volume.voxels, volume)))[1].affine, tilted)


def test_slicer_finds_the_names_of_the_structures(tmp_path):
    volume = volume_of("u1")
    voxels = volume.voxels % 3
    path = write_volume(str(tmp_path / "x"), ".nrrd", voxels, volume, {1: "Tumour", 2: "Oedema"})
    image = sitk.ReadImage(str(path))
    assert path.name == "x.seg.nrrd"
    assert [image.GetMetaData(f"Segment{n}_{key}") for n in (0, 1) for key in ("Name", "LabelValue", "Extent")] == [
        "Tumour", "1", "0 6 0 5 0 4", "Oedema", "2", "0 6 0 5 0 4",
    ]  # fmt: skip
    assert {s.name for s in structures_of(read_volume(str(path)))} == {"Tumour", "Oedema"}


@pytest.mark.parametrize("ending", list(FORMATS))
def test_scan_and_segmentation_are_saved_together(tmp_path, ending):
    voxels, label = np.random.default_rng(0).integers(0, 99, (20, 20, 12), np.int16), np.zeros((20, 20, 12), np.uint8)
    label[3:6, 3:6, 3:6] = 1
    folder = tmp_path / "in" / "case_01"
    folder.mkdir(parents=True), (tmp_path / "out").mkdir()
    (folder / "case_01_t1.nii").write_bytes(make_nifti(voxels, np.eye(4)))
    (folder / "case_01_seg.nii").write_bytes(make_nifti(label, np.eye(4)))
    library = scan(tmp_path / "in")
    result = save_volumes(library, library.series, [], tmp_path / "out", Options(research=True, hide_faces=False), ending=ending)
    names = sorted(p.name for p in result.folder.glob("*/*"))
    mask = ".seg.nrrd" if ending == ".nrrd" else ending
    assert result.saved == 2 and names == sorted([f"001_t1{ending}", f"001_t1_mask{mask}", "001_t1_mask.json"])
    assert json.loads(next(result.folder.rglob("*.json")).read_text())["labels"]["background"] == 0
    listed = (result.folder / "volumes.csv").read_text("utf-8-sig")
    assert f"001_t1_mask{mask}" in listed
    if ending != ".npz":  # what was saved can be opened again, and scan and segmentation find each other
        again = scan(result.folder)
        (found,) = [s for s in again.series if s.is_mask]
        assert found.scan is not None and np.array_equal(load_volume(found.first.path)[0], label)


@pytest.mark.parametrize("ending", FILES)
def test_time_points_stay(make_scan, tmp_path, ending):
    for t in range(3):
        for z in range(4):
            make_scan(f"{t}_{z}", z=2.0 * z, number=4 * t + z + 1, RepetitionTime=2000)
    (tmp_path / "out").mkdir()
    library = scan(make_scan.folder)
    result = save_volumes(library, library.series, [], tmp_path / "out", Options(research=True, hide_faces=False), ending=ending)
    (path,) = result.folder.rglob(f"*{ending}")
    image = sitk.ReadImage(str(path))
    assert image.GetSize() == (128, 128, 4, 3) and np.allclose(image.GetSpacing()[2:], (2, 2))


# ---- the order of the axes

SLANTED = np.array([[0.1, -0.2, -2.4, 40], [0.74, 0.05, 0.3, -70], [-0.05, 0.72, -0.5, 9], [0, 0, 0, 1]])


@pytest.mark.parametrize(
    "affine", [TURNED, SLANTED, np.diag([-1.0, -1, 3, 1]), np.array([[0, 0, 2.0, 0], [1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])]
)
@pytest.mark.parametrize("wanted", ["RAS", "LPS", "LIA", "SPR"])
def test_every_voxel_stays_at_its_place(affine, wanted):
    volume = volume_of(affine=affine)
    voxels, after = turned(volume.voxels, volume, wanted)
    assert orientation_of(after.affine) == wanted and sorted(after.zooms) == pytest.approx(sorted(volume.zooms))
    back = np.linalg.inv(after.affine) @ affine
    for i, j, k in np.ndindex(volume.voxels.shape):
        a, b, c, _ = np.round(back @ (i, j, k, 1), 6).astype(int)
        assert voxels[a, b, c] == volume.voxels[i, j, k]


@pytest.mark.parametrize("wanted", ["RAS", "LPS"])
@pytest.mark.parametrize("ending", FILES)
def test_itk_turns_it_the_same_way(tmp_path, wanted, ending):
    volume = volume_of(affine=TURNED)
    before = sitk.ReadImage(str(write_volume(str(tmp_path / "a"), ending, volume.voxels, volume)))
    voxels, after = turned(volume.voxels, volume, wanted)
    ours, theirs = sitk.ReadImage(str(write_volume(str(tmp_path / "b"), ending, voxels, after))), sitk.DICOMOrient(before, wanted)
    assert np.array_equal(sitk.GetArrayFromImage(ours), sitk.GetArrayFromImage(theirs))
    for one, other in (
        (ours.GetOrigin(), theirs.GetOrigin()),
        (ours.GetDirection(), theirs.GetDirection()),
        (ours.GetSpacing(), theirs.GetSpacing()),
    ):
        assert np.allclose(one, other, atol=1e-4)


def test_it_is_optional(tmp_path):
    volume = volume_of()
    for wanted in ("", orientation_of(TURNED)):
        voxels, after = turned(volume.voxels, volume, wanted)
        assert voxels is volume.voxels and after is volume


@pytest.mark.parametrize("ending", list(FORMATS))
def test_scan_and_segmentation_turn_together(tmp_path, ending):
    voxels, label = np.random.default_rng(0).integers(0, 99, (20, 22, 12), np.int16), np.zeros((20, 22, 12), np.uint8)
    label[3:6, 4:9, 2:5] = 1
    voxels[label > 0] = 500  # so that the segmentation can be told from the scan
    folder = tmp_path / "in" / "case_01"
    folder.mkdir(parents=True), (tmp_path / "out").mkdir()
    (folder / "case_01_t1.nii").write_bytes(make_nifti(voxels, TURNED))
    (folder / "case_01_seg.nii").write_bytes(make_nifti(label, TURNED))
    library = scan(tmp_path / "in")
    options = Options(research=True, hide_faces=False)
    result = save_volumes(library, library.series, [], tmp_path / "out", options, ending=ending, orientation="ras")
    found = {"mask" in p.name: p for p in result.folder.glob("*/*") if p.suffix != ".json"}
    read = (lambda p: np.load(p)["voxels"]) if ending == ".npz" else (lambda p: load_volume(str(p))[0])
    assert read(found[False]).shape == (12, 20, 22) and np.array_equal(read(found[True]) > 0, read(found[False]) == 500)
    assert (result.folder / "volumes.csv").read_text("utf-8-sig").count(",RAS,") == 2


@pytest.mark.parametrize("name, code", [("ras", "RAS"), (" LPS ", "LPS"), ("lia", "LIA"), ("", "")])
def test_names_of_orientations(name, code):
    assert read_orientation(name) == code


@pytest.mark.parametrize("name", ["RRS", "RA", "XYZ", "RASS"])
def test_what_is_no_orientation(name):
    with pytest.raises(ValueError, match="no orientation"):
        read_orientation(name)


@pytest.mark.parametrize("name, ending", [("nrrd", ".nrrd"), (".NII.GZ", ".nii.gz"), ("NIfTI", ".nii.gz"), ("numpy", ".npz")])
def test_names_of_formats(name, ending):
    assert read_format(name) == ending


def test_command_line(make_scan, tmp_path, capsys):
    for z in range(4):
        make_scan(f"{z}", z=2.0 * z, number=z + 1)
    (tmp_path / "out").mkdir()
    assert main(["volumes", str(make_scan.folder), str(tmp_path / "out"), "--keep-faces", "--format", "mha", "--orientation", "RAS"]) == 0
    (saved,) = tmp_path.glob("out/*/*/*.mha")
    assert orientation_of(load_volume(str(saved))[1].affine) == "RAS"
    assert main(["volumes", str(make_scan.folder), str(tmp_path / "out"), "--format", "gipl"]) == 2
    assert "There is: nii.gz, nii, nrrd" in capsys.readouterr().err
    assert len(list(tmp_path.glob("out/*"))) == 1
