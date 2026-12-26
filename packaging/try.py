"""Use the finished app as a person would: read a folder, save a table, a clean copy and volumes."""

import subprocess
import sys
import tempfile

from pathlib import Path

import numpy as np

from pydicom.data import get_testdata_file

from scantidy.read.nifti import make_nifti

place = Path(sys.argv[1])
program = next(
    p for p in (place / "scantidy.app/Contents/MacOS/scantidy", place / "scantidy/scantidy.exe", place / "scantidy/scantidy") if p.exists()
)
folder = Path(tempfile.mkdtemp())
source, out = folder / "in", folder / "out"
source.mkdir(), out.mkdir()
for name in ("CT_small.dcm", "examples_palette.dcm", "JPEG2000.dcm", "JPEGLSNearLossless_08.dcm", "SC_rgb_jpeg_gdcm.dcm"):
    if found := get_testdata_file(name, download=False):
        (source / name).write_bytes(Path(found).read_bytes())
voxels = np.random.default_rng(0).integers(0, 900, (24, 24, 12)).astype(np.int16)
(source / "case_01_t1.nii").write_bytes(make_nifti(voxels, np.eye(4)))
(source / "case_01_seg.nii").write_bytes(make_nifti((voxels > 800).astype(np.uint8), np.eye(4)))

for words in (
    ["--version"],
    ["table", source, folder / "t.csv"],
    ["share", source, out],
    ["volumes", source, out, "--keep-faces"],
    ["copy", source, out],
):
    done = subprocess.run([program, *map(str, words)], capture_output=True, text=True, timeout=300)
    print(words[0], done.returncode, done.stdout[-600:], done.stderr[-2000:])
    if done.returncode:
        sys.exit(f"{words[0]} failed")
saved = [p for p in out.rglob("*") if p.is_file()]
print(len(saved), "files saved")
licences = list(place.rglob("licenses/README.txt"))
text = licences[0].read_text(encoding="utf-8") if licences else ""
if "x265" not in text or not list(place.rglob("licenses/pillow_heif/LICENSES_bundled.txt")):
    sys.exit("The licences of the libraries are missing")
sys.exit(0 if (folder / "t.csv").exists() and len(saved) >= 15 else "Too few files were saved")
