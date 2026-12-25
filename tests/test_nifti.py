import gzip
import struct

import numpy as np
import pytest

from scantidy.read.names import patient_from_path
from scantidy.read.volumes import load_slice
from scantidy.save.private import save_without_details
from scantidy.save.sorted import save_sorted
from scantidy.scan import scan


def write_nifti(path, voxels, affine=None, text=b"Kowalska", cut=0):
    affine = np.diag([1.0, 1.0, 1.0, 1.0]) if affine is None else np.array(affine, float)
    head = bytearray(352)
    struct.pack_into("<i", head, 0, 348)
    struct.pack_into("<8h", head, 40, 3, *voxels.shape, 1, 1, 1, 1)
    struct.pack_into("<2h", head, 70, 4, 16)
    struct.pack_into("<8f", head, 76, 1, *np.linalg.norm(affine[:3, :3], axis=0), 1, 1, 1, 1)
    struct.pack_into("<f", head, 108, 352)
    head[148 : 148 + len(text)] = text
    struct.pack_into("<2h", head, 252, 0, 1)
    struct.pack_into("<12f", head, 280, *affine[:3].ravel())
    head[344:348] = b"n+1\0"
    data = bytes(head) + voxels.astype("<i2").tobytes(order="F")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = data[: len(data) - cut]
    path.write_bytes(gzip.compress(data) if path.name.endswith(".gz") else data)
    return path


@pytest.fixture
def brats(tmp_path):
    """Laid out like BraTS: one folder per patient, one file per contrast."""
    rng = np.random.default_rng(0)
    for p in range(6):
        for name in ("flair", "t1", "t2"):
            if (p, name) != (3, "t2"):
                shape = (20, 24, 12) if (p, name) != (4, "t1") else (20, 24, 10)
                patient = f"BraTS2021_{p:05d}"
                write_nifti(tmp_path / f"in/{patient}/{patient}_{name}.nii.gz", rng.integers(0, 900, shape))
    return tmp_path / "in"


def test_volumes_are_found_and_named(brats):
    library = scan(brats)
    first = library.series[0]
    assert len(library.series) == 17 and (first.patient, first.name, first.modality) == ("BraTS2021_00000", "flair", "NIfTI")
    assert first.frames == 12


def test_a_missing_volume_and_another_grid_are_reported(brats):
    found = {(s.patient[-1], f.code) for s in scan(brats).series for f in s.findings}
    assert found == {("3", "file-missing"), ("4", "other-grid")}


@pytest.mark.parametrize("name", ["a.nii", "a.nii.gz"])
def test_cut_off_file(tmp_path, name):
    write_nifti(tmp_path / "in" / name, np.ones((9, 9, 9)), cut=200)
    assert "damaged" in {f.code for f in scan(tmp_path / "in").series[0].findings}


def test_slices_are_shown_the_way_radiologists_see_them(tmp_path):
    """The marker is at the patient's right, front and top, whatever the order of the axes in the file."""
    voxels = np.zeros((10, 12, 8), np.int16)
    voxels[8, 10, 6] = 100  # x grows to the right, y to the front, z to the top
    a = write_nifti(tmp_path / "a.nii", voxels)
    b = write_nifti(tmp_path / "b.nii", voxels[::-1, ::-1], np.array([[-1, 0, 0, 9], [0, -1, 0, 11], [0, 0, 1, 0], [0, 0, 0, 1]]))
    c = write_nifti(tmp_path / "c.nii.gz", voxels.transpose(2, 0, 1), np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1]]))
    for path in (a, b, c):
        values, _ = load_slice(str(path), 6)
        assert values.shape == (12, 10) and np.argwhere(values).tolist() == [[1, 1]]


def test_copy_without_details(brats, tmp_path):
    library = scan(brats)
    out = tmp_path / "out"
    out.mkdir()
    result = save_without_details(library, library.series, [], out)
    files = list(result.folder.rglob("*.nii.gz"))
    assert len(files) == 17 and {p.name[4:] for p in files} == {"flair.nii.gz", "t1.nii.gz", "t2.nii.gz"}
    assert not any(b"Kowalska" in gzip.decompress(p.read_bytes()) or "BraTS" in str(p.relative_to(out)) for p in files)
    assert len({p.parent.name for p in files}) == 6
    assert len(save_sorted(library, library.series, [], out).folder.joinpath("Scans/NIfTI").glob("*").__iter__().__next__().name) > 0


@pytest.mark.parametrize(
    "path, patient",
    [
        ("/data/ds/sub-01/anat/sub-01_T1w.nii.gz", "sub-01"),
        ("/data/kaggle/TCGA_CS_4941_19960909/TCGA_CS_4941_19960909_12.tif", "TCGA-CS-4941"),
        ("/data/BraTS2021_00100/BraTS2021_00100_t1ce.nii.gz", "BraTS2021_00100"),
        ("/data/patient 12/slice_3.png", "patient 12"),
        ("/data/glioma_tumor/image(12).jpg", ""),
        ("/data/2024/IMG_4102.jpg", ""),
        ("/data/train/gg (4).jpg", ""),
    ],
)
def test_patient_is_read_only_from_sure_names(path, patient):
    assert patient_from_path(path) == patient


def test_minus_zero_is_zero(tmp_path):
    """BraTS stores -0.0 in its masks and 0.0 in its images."""
    turned = np.array([[-1, 0, 0, 0], [0, -1, 0, 239], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    for p in range(6):
        for name, affine in {
            "t1": turned,
            "seg": turned * [-1, -1, 1, 1] * [-1, -1, 1, 1] + 0.0,
            "t2": np.where(turned == 0, -0.0, turned),
        }.items():
            write_nifti(tmp_path / f"in/case{p}/case{p}_{name}.nii.gz", np.ones((9, 9, 9)), affine)
    assert not [f for s in scan(tmp_path / "in").series for f in s.findings]
