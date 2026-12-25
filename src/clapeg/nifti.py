"""NIfTI volumes (.nii, .nii.gz): the usual format of research data such as BraTS or BIDS."""

from __future__ import annotations

import gzip
import os
import re
import struct
import zlib

from functools import lru_cache
from pathlib import Path

import numpy as np

from clapeg.model import Image

NAMES = (".nii", ".nii.gz")
TYPES = {
    2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8", 256: "i1", 512: "u2", 768: "u4", 1024: "i8", 1280: "u8",
}  # fmt: skip
CONTRASTS = r"t1|t1w|t1c|t1ce|t1gd|t1n|t2|t2w|t2f|flair|adc|dwi|swi|asl|pd|bold|seg|mask|label|labels|ct|pet"


def is_nifti(path: str) -> bool:
    return path.lower().endswith(NAMES)


def open_file(path: str):
    with open(path, "rb") as stream:
        packed = stream.read(2) == b"\x1f\x8b"
    return gzip.open(path) if packed else open(path, "rb")


class Header:
    """The parts of a NIfTI-1 or NIfTI-2 header that are needed here."""

    def __init__(self, data: bytes) -> None:
        for order in "<>":
            size = struct.unpack(order + "i", data[:4])[0]
            if size in (348, 540):
                break
        else:
            raise ValueError("no NIfTI header")
        self.order, self.size = order, size

        def get(kind: str, one: int, two: int, wide: str = "") -> tuple:
            kind, at = (order + kind, one) if size == 348 else (order + (wide or kind), two)
            return struct.unpack_from(kind, data, at)

        dims = get("8h", 40, 16, "8q")
        self.shape = tuple(max(1, int(n)) for n in dims[1 : 1 + max(3, min(7, dims[0]))])
        self.code = get("h", 70, 12)[0]
        zooms = get("8f", 76, 104, "8d")
        self.zooms = tuple(abs(float(z)) or 1.0 for z in zooms[1:4])
        self.offset = int(get("f", 108, 168, "q")[0])
        slope, shift = get("2f", 112, 176, "2d")
        self.slope, self.shift = (slope, shift) if np.isfinite(slope) and slope not in (0, 1) or shift else (1.0, 0.0)
        self.slope = self.slope if np.isfinite(self.slope) and self.slope else 1.0
        self.shift = self.shift if np.isfinite(self.shift) else 0.0
        qform, sform = get("2h", 252, 344, "2i")
        self.oriented = qform > 0 or sform > 0
        self.affine = np.diag([*self.zooms, 1.0])
        if sform > 0:
            self.affine[:3] = np.array(get("12f", 280, 400, "12d")).reshape(3, 4)
        elif qform > 0:
            b, c, d, x, y, z = get("6f", 256, 352, "6d")
            a = max(0.0, 1 - b * b - c * c - d * d) ** 0.5
            turn = np.array(
                [
                    [a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                    [2 * (b * c + a * d), a * a + c * c - b * b - d * d, 2 * (c * d - a * b)],
                    [2 * (b * d - a * c), 2 * (c * d + a * b), a * a + d * d - c * c - b * b],
                ]
            )
            self.affine[:3, :3] = turn * [*self.zooms[:2], self.zooms[2] * (-1 if zooms[0] < 0 else 1)]
            self.affine[:3, 3] = x, y, z

    @property
    def voxel_bytes(self) -> int:
        return np.dtype(TYPES[self.code]).itemsize if self.code in TYPES else {32: 8, 128: 3, 1792: 16, 2304: 4}.get(self.code, 0)

    def axes(self) -> list[tuple[int, int]]:
        """For right, front and top of the patient: which array axis, and its direction."""
        steps = self.affine[:3, :3] / np.maximum(np.linalg.norm(self.affine[:3, :3], axis=0), 1e-9)
        left, found = [0, 1, 2], {}
        for _ in range(3):
            world, axis = max(((w, a) for w in range(3) if w not in found for a in left), key=lambda wa: abs(steps[wa]))
            found[world] = (axis, 1 if steps[world, axis] >= 0 else -1)
            left.remove(axis)
        return [found[w] for w in range(3)]


def read_nifti(path: str, root: str = "") -> Image:
    """Header only; a cut-off .nii.gz is recognised by the length stored in its last bytes."""
    size = os.path.getsize(path)
    with open_file(path) as stream:
        packed = isinstance(stream, gzip.GzipFile)
        try:
            header = Header(stream.read(544))
        except (EOFError, zlib.error, struct.error) as error:
            raise ValueError("the file is damaged") from error
    expected = header.offset + int(np.prod(header.shape)) * header.voxel_bytes
    with open(path, "rb") as stream:
        stream.seek(-8, os.SEEK_END)
        checksum, length = struct.unpack("<II", stream.read(8))
    damaged, print_ = "", ""
    if not header.voxel_bytes:
        damaged = "Unknown kind of voxel"
    elif packed and length < expected % 2**32:
        damaged = "The file is cut short"
    elif not packed and size < expected:
        damaged = f"The file is cut short: {100 * size // expected}% is present"
    elif packed:
        print_ = f"gz{checksum:08x}{length:08x}"  # gzip already stored a checksum of the whole content
    (right, _), (front, _), (top, _) = header.axes()
    zoom = header.zooms
    patient = patient_from_path(path)
    tags = {
        "Modality": "NIfTI",
        "PatientID": patient,
        "SeriesInstanceUID": f"nifti:{path}",
        "SeriesDescription": series_name(path, patient),
        "Rows": str(header.shape[front]),
        "Columns": str(header.shape[right]),
        "NumberOfFrames": str(header.shape[top]),
        "PixelSpacing": f"{zoom[front]:.4g}\\{zoom[right]:.4g}",
        "SliceThickness": f"{zoom[top]:.4g}",
        "Grid": " ".join(f"{round(float(v), 2) + 0.0:g}" for v in (*header.shape[:3], *header.affine[:3].ravel())),  # + 0.0: no "-0",
    }
    if len(header.shape) > 3 and header.shape[3] > 1:
        tags["NumberOfTemporalPositions"] = str(header.shape[3])
    if not header.oriented:
        tags["NoOrientation"] = "YES"
    return Image(path, size, "", None, None, {k: v for k, v in tags.items() if v}, print_, damaged)


def stem(path: str) -> str:
    return re.sub(r"(?i)(\.nii)?(\.[a-z0-9]+)?$", "", os.path.basename(path)) if "." in os.path.basename(path) else os.path.basename(path)


def patient_from_path(path: str) -> str:
    """The patient, if a folder or file name states it clearly. A guess is worse than nothing, so only sure patterns count."""
    parts = Path(path).parts
    name = stem(path)
    for text in (name, *reversed(parts[:-1])):
        for pattern in (
            r"(?<![A-Za-z0-9])sub-[A-Za-z0-9]+",  # BIDS
            r"TCGA[-_][A-Z0-9]{2}[-_][A-Z0-9]{4}(?![A-Za-z0-9])",
            r"(?<![A-Za-z0-9])CPTAC[-_][A-Za-z0-9]+|(?<![A-Za-z0-9])C3[LN][-_]\d{5}",
            r"(?i)(?<![A-Za-z])(?:patient|subject|case|pat|subj)[-_ ]?\d+",
            r"BraTS[A-Za-z0-9]*[-_](?:[A-Za-z]+[-_])*\d{3,}(?:-\d{3})?",
        ):
            if found := re.search(pattern, text):
                return found[0].replace("_", "-").upper() if found[0].startswith("TCGA") else found[0]
    parent = parts[-2] if len(parts) > 1 else ""
    if len(parent) >= 3 and any(c.isdigit() for c in parent) and name.casefold().startswith(parent.casefold()):
        return parent
    return ""


def series_name(path: str, patient: str) -> str:
    name = stem(path)
    if patient and name.casefold().startswith(patient.casefold()):
        name = name[len(patient) :].strip("-_ .") or name
    return name


# ---------------------------------------------------------------- voxels


@lru_cache(maxsize=2)
def _volume(path: str, changed: int) -> tuple[np.ndarray, Header]:
    with open_file(path) as stream:
        data = stream.read()
    header = Header(data)
    if header.code not in TYPES:
        raise ValueError("colour and complex volumes cannot be shown")
    count = int(np.prod(header.shape[:3]))  # of several time points, the first
    voxels = np.frombuffer(data, np.dtype(header.order + TYPES[header.code]), count, header.offset)
    return voxels.reshape(header.shape[:3], order="F"), header


def load_volume(path: str) -> tuple[np.ndarray, Header]:
    return _volume(path, os.stat(path).st_mtime_ns)


def load_slice(path: str, index: int) -> tuple[np.ndarray, float]:
    """One axial slice as radiologists see it (front up, patient's right on the left), and its pixel aspect."""
    voxels, header = load_volume(path)
    (right, x), (front, y), (top, z) = header.axes()
    ordered = voxels.transpose(front, right, top)
    index = min(index, ordered.shape[2] - 1)
    part = ordered[:, :, index if z > 0 else ordered.shape[2] - 1 - index]
    part = part[::-1] if y > 0 else part  # first row: front
    part = part[:, ::-1] if x > 0 else part  # first column: patient's right
    values = part.astype(np.float32) * header.slope + header.shift
    return np.nan_to_num(values), header.zooms[front] / header.zooms[right]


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


def scan_geometry(header: Header) -> tuple[list, list, list]:
    """Origin, spacing and direction as ITK expects them (LPS)."""
    affine = np.diag([-1, -1, 1, 1]) @ header.affine
    spacing = np.maximum(np.linalg.norm(affine[:3, :3], axis=0), 1e-6)
    return affine[:3, 3].tolist(), spacing.tolist(), (affine[:3, :3] / spacing).ravel().tolist()


def remove_face(data: bytearray, header: Header, alignment) -> None:
    from clapeg.visible import face_in_slice

    voxels = np.frombuffer(data, np.dtype(header.order + TYPES[header.code]), int(np.prod(header.shape)), header.offset)
    voxels = voxels.reshape(header.shape, order="F")
    affine = np.diag([-1, -1, 1, 1]) @ header.affine
    empty = voxels[..., 0].min() if voxels.ndim > 3 else voxels.min()
    for k in range(header.shape[2]):
        start = affine[:3, 2] * k + affine[:3, 3]
        face = face_in_slice(alignment, start, affine[:3, 1], affine[:3, 0], header.shape[:2])  # rows: first axis
        voxels[:, :, k][face] = empty


__all__ = [
    "CONTRASTS",
    "Header",
    "clean_nifti",
    "is_nifti",
    "load_slice",
    "load_volume",
    "patient_from_path",
    "read_nifti",
    "scan_geometry",
]
