"""Volumes in one file: NIfTI, NRRD (3D Slicer) and MetaImage (ITK). They look the same to the rest of the program."""

from __future__ import annotations

import os
import re

from functools import lru_cache

import numpy as np

from scantidy.model import Image
from scantidy.read import nifti
from scantidy.read.labels import looks_like_mask, structures_in
from scantidy.read.names import patient_from_path, series_name
from scantidy.read.nifti import Grid

KINDS = {".nii": "NIfTI", ".nii.gz": "NIfTI", ".nrrd": "NRRD", ".nhdr": "NRRD", ".mha": "MetaImage", ".mhd": "MetaImage"}


def is_volume(path: str) -> bool:
    return path.lower().endswith(tuple(KINDS))


def kind_of(path: str) -> str:
    return next(kind for ending, kind in KINDS.items() if path.lower().endswith(ending))


def read_volume(path: str) -> Image:
    """Header only. Segmentations are small and are read in full, to say what is marked in them."""
    size = os.path.getsize(path)
    names: dict[int, str] = {}
    grid: Grid
    if nifti.is_nifti(path):
        grid, damaged, print_ = nifti.read_header(path)
    else:
        grid, names = _read_itk_header(path)
        damaged, print_ = "", ""
    (across, _), (down, _), (through, _) = shown_axes(grid)
    zoom = grid.zooms
    patient = patient_from_path(path)
    tags = {
        "Modality": kind_of(path),
        "PatientID": patient,
        "SeriesInstanceUID": f"file:{path}",
        "SeriesDescription": series_name(path, patient),
        "Rows": str(grid.shape[down]),
        "Columns": str(grid.shape[across]),
        "NumberOfFrames": str(grid.shape[through]),
        "PixelSpacing": f"{zoom[down]:.4g}\\{zoom[across]:.4g}",
        "SliceThickness": f"{zoom[through]:.4g}",
        "Grid": " ".join(f"{round(float(v), 2) + 0.0:g}" for v in (*grid.shape[:3], *grid.affine[:3].ravel())),  # + 0.0: no "-0"
    }
    if len(grid.shape) > 3 and grid.shape[3] > 1:
        tags["NumberOfTemporalPositions"] = str(grid.shape[3])
    if not grid.oriented:
        tags["NoOrientation"] = "YES"
    if not damaged and looks_like_mask(path) and "NumberOfTemporalPositions" not in tags:
        tags |= structures_in(*load_volume(path), names)
    return Image(path, size, "", None, None, {k: v for k, v in tags.items() if v}, print_, damaged)


def data_file(path: str) -> str:
    """.mhd and .nhdr hold only the header; the voxels lie in a second file. "" when everything is in one."""
    if not path.lower().endswith((".mhd", ".nhdr")):
        return ""
    with open(path, "rb") as stream:
        found = re.search(rb"(?im)^(?:ElementDataFile\s*=|data ?file\s*:)\s*(\S.*?)\s*$", stream.read(65536))
    name = found[1].decode("utf-8", "replace") if found else ""
    beside = os.path.join(os.path.dirname(path), name)
    return beside if name and name.upper() not in ("LOCAL", "LIST") and os.path.isfile(beside) else ""


def shown_axes(grid: Grid) -> list[tuple[int, int]]:
    """For the columns, rows and slices of the shown images: which array axis, and its direction.

    Slices are shown the way they were scanned: across the axis with the thickest steps, and from below (axial)
    when all are alike. Columns start at the patient's right or front, rows at the front or head.
    """
    right, front, head = grid.axes()
    thick = max((right, front, head), key=lambda a: grid.zooms[a[0]] * (1.5 if a is head else 1.0))
    if thick is right:
        return [front, head, right]
    return [right, head, front] if thick is front else [right, front, head]


@lru_cache(maxsize=3)
def _volume(path: str, changed: int) -> tuple[np.ndarray, Grid]:
    if nifti.is_nifti(path):
        return nifti.read_voxels(path)
    import SimpleITK as sitk

    image = sitk.ReadImage(path)
    voxels = sitk.GetArrayFromImage(image)
    if image.GetNumberOfComponentsPerPixel() > 1:  # of several values per voxel, the first
        voxels = voxels[..., 0]
    while voxels.ndim > 3:
        voxels = voxels[0]
    return voxels.transpose(2, 1, 0), _grid_of(image)


def load_volume(path: str) -> tuple[np.ndarray, Grid]:
    """Voxels ordered as in the file (first axis first), and where they lie."""
    return _volume(path, os.stat(path).st_mtime_ns)


def load_slice(path: str, index: int) -> tuple[np.ndarray, float]:
    """One slice as radiologists see it (front or head up, patient's right on the left), and its pixel aspect."""
    voxels, grid = load_volume(path)
    (across, x), (down, y), (through, z) = shown_axes(grid)
    ordered = voxels.transpose(down, across, through)
    index = min(index, ordered.shape[2] - 1)
    part = ordered[:, :, index if z > 0 else ordered.shape[2] - 1 - index]
    part = part[::-1] if y > 0 else part
    part = part[:, ::-1] if x > 0 else part
    values = part.astype(np.float32) * grid.slope + grid.shift
    return np.nan_to_num(values), grid.zooms[down] / grid.zooms[across]


def scan_geometry(grid: Grid) -> tuple[list, list, list]:
    """Origin, spacing and direction as ITK expects them (LPS)."""
    affine = np.diag([-1, -1, 1, 1]) @ grid.affine
    spacing = np.maximum(np.linalg.norm(affine[:3, :3], axis=0), 1e-6)
    return affine[:3, 3].tolist(), spacing.tolist(), (affine[:3, :3] / spacing).ravel().tolist()


# ---- NRRD and MetaImage


def _read_itk_header(path: str) -> tuple[Grid, dict[int, str]]:
    import SimpleITK as sitk

    reader = sitk.ImageFileReader()
    reader.SetFileName(path)
    try:
        reader.ReadImageInformation()
    except RuntimeError as error:
        raise ValueError(str(error).strip().splitlines()[-1]) from error
    names = {}
    for number in range(256):  # names of the segments, as 3D Slicer stores them
        if not reader.HasMetaDataKey(f"Segment{number}_Name"):
            break
        value = reader.GetMetaData(f"Segment{number}_LabelValue") if reader.HasMetaDataKey(f"Segment{number}_LabelValue") else "1"
        names[int(value)] = reader.GetMetaData(f"Segment{number}_Name")
    return _grid_of(reader), names


def _grid_of(image) -> Grid:
    size, count = image.GetSize(), image.GetDimension()
    shape = tuple(int(n) for n in (*size, 1, 1)[: max(3, count)])
    spacing = (list(image.GetSpacing()) + [1.0, 1.0])[:3]
    direction = np.array(image.GetDirection()).reshape(count, count)
    affine = np.eye(4)
    used = min(3, count)
    affine[:used, :used] = direction[:used, :used]
    affine[:3, :3] = affine[:3, :3] * spacing
    affine[:used, 3] = image.GetOrigin()[:used]
    return Grid(shape, tuple(float(s) for s in spacing), np.diag([-1, -1, 1, 1]) @ affine)
