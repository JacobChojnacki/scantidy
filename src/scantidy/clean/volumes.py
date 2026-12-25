"""Clean one volume (NIfTI, NRRD, MetaImage): free text, extensions and, if wanted, the face. The result is always NIfTI."""

from __future__ import annotations

import gzip

import numpy as np

from scantidy.clean.heads import Alignment, face_in_slice
from scantidy.read.nifti import TYPES, Header, is_nifti, make_nifti, open_file
from scantidy.read.volumes import load_volume


def clean_volume(source: str, alignment: Alignment | None = None) -> bytes:
    """The volume without free text and, if wanted, without the face. Voxels and position stay."""
    if is_nifti(source):
        return clean_nifti(source, alignment)
    voxels, grid = load_volume(source)
    if alignment is not None and not alignment.brain_only:
        voxels = voxels.copy()
        empty_face(voxels, grid.affine, alignment)
    return pack(make_nifti(voxels, grid.affine))


def pack(data: bytes, level: int = 6) -> bytes:
    return gzip.compress(data, level, mtime=0)


def clean_nifti(source: str, alignment: Alignment | None = None) -> bytes:
    with open_file(source) as stream:
        data = bytearray(stream.read())
    header = Header(bytes(data[:544]))
    texts = ((4, 32), (148, 104), (328, 16)) if header.size == 348 else ((240, 104), (508, 16))
    for at, length in texts:  # data_type and db_name, descrip and aux_file, intent_name
        data[at : at + length] = b"\0" * length
    end = 348 if header.size == 348 else 540
    data[end : header.offset] = b"\0" * (header.offset - end)  # header extensions can hold anything
    del data[header.offset + int(np.prod(header.shape)) * header.voxel_bytes :]
    if alignment is not None and not alignment.brain_only:
        voxels = np.frombuffer(data, np.dtype(header.order + TYPES[header.code]), int(np.prod(header.shape)), header.offset)
        empty_face(voxels.reshape(header.shape, order="F"), header.affine, alignment)
    return pack(bytes(data))


def empty_face(voxels: np.ndarray, affine: np.ndarray, alignment: Alignment) -> None:
    """Set the face region to the lowest value, in place."""
    voxels[face_region(voxels.shape[:3], affine, alignment)] = voxels[..., 0].min() if voxels.ndim > 3 else voxels.min()


def face_region(shape: tuple[int, ...], affine: np.ndarray, alignment: Alignment) -> np.ndarray:
    """Which voxels belong to the face. `affine`: voxel to patient (right, front, head)."""
    lps = np.diag([-1, -1, 1, 1]) @ affine
    region = np.zeros(shape, bool, order="F")
    for k in range(shape[2]):
        start = lps[:3, 2] * k + lps[:3, 3]
        region[:, :, k] = face_in_slice(alignment, start, lps[:3, 1], lps[:3, 0], (shape[0], shape[1]))  # rows: first axis
    return region
