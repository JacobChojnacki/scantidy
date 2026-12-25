"""Writing and faces. The ultrasound images are real ones that come with pydicom; the head is the average head of pydeface."""

import io

import numpy as np
import pydicom
import pytest

from pydicom.data import get_testdata_file

from scantidy.clean.codes import Coder
from scantidy.clean.dicom import clean_dicom
from scantidy.clean.faces import find_faces
from scantidy.clean.header import Options
from scantidy.clean.heads import _face_region, _head, align_head
from scantidy.clean.writing import find_text, lines_of, written_on_all
from scantidy.read.pixels import load_slice
from scantidy.save.private import save_without_details
from scantidy.scan import scan


@pytest.mark.parametrize("name", ["examples_palette.dcm", "examples_rgb_color.dcm", "examples_ybr_color.dcm"])
def test_writing_in_real_ultrasound_is_blacked_out(name, tmp_path):
    source = get_testdata_file(name)
    before = load_slice(source)
    assert len(find_text(before.values)) >= 5
    data, cleaned = clean_dicom(source, Coder(b"k" * 32), Options(), cover_text=True)
    path = tmp_path / "a.dcm"
    path.write_bytes(data)
    after = load_slice(str(path))
    assert cleaned.places >= 5 and after.values.shape == before.values.shape
    assert not [b for b in lines_of(after.values) if after.values[b[1] : b[3], b[0] : b[2]].max() > 60 and b in lines_of(before.values)]
    changed = (np.abs(after.values.astype(int) - before.values.astype(int)).max(axis=2) > 40).mean()
    assert changed < 0.2  # the picture itself stays
    assert pydicom.dcmread(io.BytesIO(data)).BurnedInAnnotation == "NO"


def test_anatomy_is_not_taken_for_writing():
    images = [load_slice(get_testdata_file(n)).values for n in ("MR_small.dcm", "CT_small.dcm")]
    assert not any(written_on_all([i]) for i in images) and not written_on_all(images)


def head_scan(shift=(0.0, 0.0, 0.0), tilt=0.0, scale=1.0, contrast=lambda v: v):
    """The average head, moved, tilted, resized and in another contrast."""
    import SimpleITK as sitk

    head = _head()
    image = sitk.GetImageFromArray(contrast(head["mean"].astype(np.float32)))
    image.SetOrigin(head["mean_origin"].tolist()), image.SetSpacing(head["mean_spacing"].tolist())
    image.SetDirection(head["mean_direction"].tolist())
    move = sitk.AffineTransform(3)
    move.Scale(scale), move.Rotate(1, 2, tilt), move.Translate(shift)
    region = _face_region()
    face = sitk.GetImageFromArray(region.astype(np.float32))
    face.SetOrigin(head["face_origin"].tolist()), face.SetSpacing(head["face_spacing"].tolist())
    face.SetDirection(head["face_direction"].tolist())
    grid = sitk.Resample(image, image, move, sitk.sitkLinear, 0.0)
    return grid, sitk.GetArrayFromImage(sitk.Resample(face, image, move, sitk.sitkNearestNeighbor, 0.0)) > 0.5


@pytest.mark.parametrize("contrast", [lambda v: v, lambda v: 255 - v + (v < 12) * (v - 255)], ids=["as T1", "inverted"])
def test_face_is_found_in_a_moved_head(contrast):
    import SimpleITK as sitk

    from scantidy.clean.heads import face_in_slice

    grid, truth = head_scan((6, -9, 11), 0.15, 1.05, contrast)
    volume = sitk.GetArrayFromImage(grid) + np.random.default_rng(0).normal(3, 2, truth.shape)
    found = align_head(volume, grid.GetOrigin(), grid.GetSpacing(), grid.GetDirection())
    assert found.reliable and not found.brain_only
    axes, step = np.array(grid.GetDirection()).reshape(3, 3), np.array(grid.GetSpacing())
    face = np.stack(
        [
            face_in_slice(
                found, np.array(grid.GetOrigin()) + axes[:, 2] * step[2] * k, axes[:, 0] * step[0], axes[:, 1] * step[1], truth.shape[1:]
            )
            for k in range(truth.shape[0])
        ]
    )
    overlap = 2 * (face & truth).sum() / (face.sum() + truth.sum())
    assert overlap > 0.85


def test_other_bodies_and_bare_brains_are_left_alone():
    z, y, x = np.mgrid[-1:1:60j, -1:1:80j, -1:1:110j]
    body = ((x / 0.9) ** 2 + (y / 0.6) ** 2 < 1) * 100.0 + ((x / 0.2) ** 2 + ((y - 0.35) / 0.15) ** 2 < 1) * 80
    body += np.random.default_rng(0).normal(0, 3, body.shape)
    assert not align_head(body, (0, 0, 0), (3.5, 3.5, 5.0), np.eye(3).ravel()).reliable
    brain = ((x / 0.6) ** 2 + (y / 0.7) ** 2 + (z / 0.7) ** 2 < 1) * (100 + 40 * np.sin(20 * x))
    assert align_head(brain, (0, 0, 0), (2.0, 2.4, 2.8), np.eye(3).ravel()).brain_only


def test_no_face_in_noise():
    assert find_faces(np.random.default_rng(0).integers(0, 255, (300, 400, 3), np.uint8)) == []


def test_faces_can_be_kept(make_photo, tmp_path):
    make_photo("a.png")
    library = scan(make_photo.folder)
    result = save_without_details(library, [], library.photos, tmp_path, Options(hide_faces=False))
    assert result.saved == 1 and not result.changed
