"""Use the finished app as a person would: read a folder, save a table, a clean copy and volumes."""

import plistlib
import subprocess
import sys
import tempfile

from pathlib import Path

import numpy as np
import pydicom

from pydicom.data import get_testdata_file

from scantidy import __version__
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
cohort = folder / "cohort"
cohort.mkdir()
for n in range(6):  # six people from two manufacturers
    one = pydicom.dcmread(get_testdata_file("CT_small.dcm"))
    one.PatientID = one.PatientName = f"P{n}"
    one.StudyInstanceUID, one.SeriesInstanceUID, one.SOPInstanceUID = f"1.{n}", f"2.{n}", f"3.{n}"
    one.Manufacturer = "GE" if n < 2 else "Siemens"
    one.PixelData = np.random.default_rng(n).integers(0, 900, one.pixel_array.shape).astype(np.int16).tobytes()
    one.save_as(cohort / f"{n}.dcm")

for words in (
    ["--version"],
    ["table", source, folder / "t.csv"],
    ["share", source, out],
    ["volumes", source, out, "--keep-faces"],
    ["volumes", source, out, "--keep-faces", "--format", "nrrd"],
    ["volumes", source, out, "--keep-faces", "--format", "mha", "--orientation", "RAS"],
    ["volumes", source, out, "--keep-faces", "--format", "npz"],
    ["copy", source, out],
    ["split", cohort, out, "--test", "manufacturer=GE", "--folds", "2"],
):
    done = subprocess.run([program, *map(str, words)], capture_output=True, text=True, timeout=300)
    print(words[0], done.returncode, done.stdout[-600:], done.stderr[-2000:])
    if done.returncode:
        sys.exit(f"{words[0]} failed")
saved = [p for p in out.rglob("*") if p.is_file()]
print(len(saved), "files saved")
if missing := [e for e in (".nii.gz", ".seg.nrrd", ".mha", ".npz") if not any(p.name.endswith(e) for p in saved)]:
    sys.exit(f"Not written: {missing}")
licences = list(place.rglob("licenses/README.txt"))
text = licences[0].read_text(encoding="utf-8") if licences else ""
if "x265" not in text or not list(place.rglob("licenses/pillow_heif/LICENSES_bundled.txt")):
    sys.exit("The licences of the libraries are missing")
if not list(place.rglob("scantidy/gui/logo.png")):
    sys.exit("The logo is missing")
if (about := place / "scantidy.app/Contents/Info.plist").exists():
    said = plistlib.loads(about.read_bytes())
    if said["CFBundleShortVersionString"] != __version__ or not (about.parent / "Resources" / said["CFBundleIconFile"]).exists():
        sys.exit(f"The app has no icon or the wrong version: {said['CFBundleShortVersionString']}")
sys.exit(0 if (folder / "t.csv").exists() and len(saved) >= 15 else "Too few files were saved")
