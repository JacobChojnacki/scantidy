"""Clean one NIfTI volume: free text, extensions and, if wanted, the face."""

from __future__ import annotations

import gzip

import numpy as np

from clapeg.clean.heads import face_in_slice
from clapeg.read.nifti import TYPES, Header, open_file


def clean_nifti(source: str, alignment=None) -> bytes:
    """The volume without free text, extensions and, if wanted, without the face. Voxels and position stay."""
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
        remove_face(data, header, alignment)
    return gzip.compress(bytes(data), 6, mtime=0)


def remove_face(data: bytearray, header: Header, alignment) -> None:

    voxels = np.frombuffer(data, np.dtype(header.order + TYPES[header.code]), int(np.prod(header.shape)), header.offset)
    voxels = voxels.reshape(header.shape, order="F")
    affine = np.diag([-1, -1, 1, 1]) @ header.affine
    empty = voxels[..., 0].min() if voxels.ndim > 3 else voxels.min()
    for k in range(header.shape[2]):
        start = affine[:3, 2] * k + affine[:3, 3]
        face = face_in_slice(alignment, start, affine[:3, 1], affine[:3, 0], header.shape[:2])  # rows: first axis
        voxels[:, :, k][face] = empty
