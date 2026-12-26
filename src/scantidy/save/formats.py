"""One volume, written as NIfTI, NRRD, MetaImage or NumPy. The values and the place in the patient are the same in all of them.

If wanted, the axes are put in the same order for every scan. They are only exchanged and reversed, so no value changes.
"""

from __future__ import annotations

import colorsys

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from scantidy.clean.volumes import pack
from scantidy.read.build import Volume
from scantidy.read.nifti import Grid, make_nifti

TILT = 1e-3  # how far from a right angle the axes may be, from rounding in the header


@dataclass(frozen=True)
class Format:
    title: str
    text: str


FORMATS = {
    ".nii.gz": Format("NIfTI (.nii.gz)", "For nnU-Net, MONAI and most research tools."),
    ".nii": Format("NIfTI, not packed (.nii)", "Larger files that open faster."),
    ".nrrd": Format("NRRD (.nrrd)", "For 3D Slicer. Segmentations carry the names of their structures."),
    ".mha": Format("MetaImage (.mha)", "For ITK, SimpleITK and elastix."),
    ".npz": Format("NumPy (.npz)", "For your own Python code: voxels, affine and spacing. Viewers do not open it."),
}
USUAL = ".nii.gz"

AS_SCANNED = ""
ORIENTATIONS = {
    AS_SCANNED: Format("as scanned", "The axes stay as they are. The file says how the patient lay."),
    "RAS": Format("RAS", "The axes run to the right, front and head of the patient, like NIfTI coordinates."),
    "LPS": Format("LPS", "The axes run to the left, back and head of the patient, like DICOM and ITK coordinates."),
}
SIDES = ("RL", "AP", "SI")  # towards the right or left, front (anterior) or back, head (superior) or feet


def read_format(name: str) -> str:
    """“nrrd”, “.NRRD” and “nii.gz” -> the ending."""
    ending = "." + name.strip().lower().lstrip(".")
    ending = {".nifti": USUAL, ".metaimage": ".mha", ".numpy": ".npz"}.get(ending, ending)
    if ending not in FORMATS:
        raise ValueError(f"“{name}” cannot be written. There is: {', '.join(f.lstrip('.') for f in FORMATS)}.")
    return ending


def read_orientation(name: str) -> str:
    """Any order of axes, such as RAS, LPS or LIA. Nothing leaves them as scanned."""
    code = name.strip().upper()
    if code and sorted(next((w for w, both in enumerate(SIDES) if c in both), 9) for c in code) != [0, 1, 2]:
        raise ValueError(f"“{name}” is no orientation. Write one letter each of R or L, A or P, and S or I, for example RAS or LPS.")
    return code


def orientation_of(affine: np.ndarray) -> str:
    """LPS: the first axis runs to the left, the second to the back, the third to the head. Of slanted scans, what is nearest."""
    found = [""] * 3
    for both, (axis, way) in zip(SIDES, Grid((1, 1, 1), (1.0, 1.0, 1.0), affine).axes()):
        found[axis] = both[0 if way > 0 else 1]
    return "".join(found)


def turned(voxels: np.ndarray, volume: Volume, orientation: str) -> tuple[np.ndarray, Volume]:
    """The same voxels at the same place in the patient, with the axes in the wanted order. Slanted scans stay slanted."""
    now = orientation_of(volume.affine)
    if orientation in (AS_SCANNED, now):
        return voxels, volume
    side = {letter: both for both in SIDES for letter in both}
    order = [next(axis for axis, letter in enumerate(now) if letter in side[wanted]) for wanted in orientation]
    affine = volume.affine.copy()
    affine[:, :3] = volume.affine[:, order]
    voxels = voxels.transpose(*order, *range(3, voxels.ndim))
    for axis, wanted in enumerate(orientation):
        if now[order[axis]] != wanted:
            affine[:, 3] += affine[:, axis] * (voxels.shape[axis] - 1)
            affine[:, axis] *= -1
            voxels = np.flip(voxels, axis)
    return voxels, replace(volume, voxels=voxels, affine=affine)


def write_volume(base: str, ending: str, voxels: np.ndarray, volume: Volume, names: dict[int, str] | None = None) -> Path:
    """`names` says that it is a segmentation, and what its numbers mean."""
    # 3D Slicer opens .seg.nrrd as a segmentation and .nrrd as an image.
    target = Path(f"{base}{'.seg.nrrd' if ending == '.nrrd' and names is not None else ending}")
    target.parent.mkdir(parents=True, exist_ok=True)
    level = 2 if voxels.dtype == np.uint8 else 5
    if ending in (".nii", ".nii.gz"):
        data = make_nifti(voxels, volume.affine, volume.zooms)
        target.write_bytes(pack(data, level) if ending == ".nii.gz" else data)
    elif ending == ".npz":
        np.savez_compressed(target, voxels=voxels, affine=volume.affine, spacing=np.array(volume.zooms[: voxels.ndim], float))
    else:
        _write_itk(target, voxels, volume, _segments(names, voxels.shape) if ending == ".nrrd" and names is not None else {}, level)
    return target


def _write_itk(target: Path, voxels: np.ndarray, volume: Volume, texts: dict[str, str], level: int) -> None:
    import SimpleITK as sitk

    place = np.diag([-1.0, -1, 1, 1]) @ volume.affine  # ITK counts left and back where NIfTI counts right and front
    spacing = np.maximum(np.linalg.norm(place[:3, :3], axis=0), 1e-6)
    turn = place[:3, :3] / spacing
    if np.abs(turn.T @ turn - np.eye(3)).max() > TILT:
        raise ValueError("The slices are tilted, as with a tilted CT gantry. Only NIfTI and NumPy can store that.")
    count = voxels.ndim
    direction = np.eye(count)
    direction[:3, :3] = turn
    native = np.ascontiguousarray(voxels.T, voxels.dtype.newbyteorder("="))
    image = sitk.GetImageFromArray(native, isVector=False)
    image.SetSpacing([*spacing.tolist(), *(float(z) or 1.0 for z in volume.zooms[3:count])])
    image.SetOrigin([*place[:3, 3].tolist(), *[0.0] * (count - 3)])
    image.SetDirection(direction.ravel().tolist())
    for key, text in texts.items():
        image.SetMetaData(key, text)
    sitk.WriteImage(image, str(target), useCompression=True, compressionLevel=level)


def _segments(names: dict[int, str], shape: tuple[int, ...]) -> dict[str, str]:
    """The fields in which 3D Slicer keeps the structures of a segmentation."""
    extent = " ".join(f"0 {n - 1}" for n in shape[:3])
    texts = {"Segmentation_MasterRepresentation": "Binary labelmap", "Segmentation_ContainedRepresentationNames": "Binary labelmap|"}
    for n, (value, name) in enumerate(sorted(names.items())):
        color = colorsys.hsv_to_rgb(n * 0.618 % 1, 0.65, 0.95)  # neighbours in the list look different
        own = {"ID": f"Segment_{value}", "Name": name, "LabelValue": str(value), "Layer": "0", "Extent": extent}
        own["Color"] = " ".join(f"{c:.3f}" for c in color)
        texts |= {f"Segment{n}_{key}": text for key, text in own.items()}
    return texts
