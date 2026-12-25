"""Small synthetic files, made on the fly. No real patient data is used anywhere."""

import numpy as np
import pydicom
import pytest

from PIL import Image as Pillow
from pydicom.data import get_testdata_file
from pydicom.uid import generate_uid


@pytest.fixture(autouse=True)
def private_home(tmp_path, monkeypatch):
    monkeypatch.setenv("SCANTIDY_HOME", str(tmp_path / "home"))


@pytest.fixture
def make_scan(tmp_path):
    """make_scan("a/1.dcm", z=2.5, PatientID="P1") writes one CT slice with its own pixels."""
    template = pydicom.dcmread(get_testdata_file("CT_small.dcm"))
    template.remove_private_tags()
    del template[0xFFFCFFFC]
    random = np.random.default_rng(0)

    def make(name, z=0.0, number=1, pixels=None, series="1.2.3", folder="in", **fields):
        import copy

        ds = copy.deepcopy(template)
        ds.PatientID, ds.PatientName, ds.PatientBirthDate = "P1", "Kowalska^Anna", "19800312"
        ds.StudyInstanceUID, ds.SeriesInstanceUID = "1.2", series
        ds.SeriesDescription, ds.StudyDescription, ds.SeriesNumber = "AX T1", "Brain", 1
        ds.BodyPartExamined = "HEAD"
        ds.ImageOrientationPatient, ds.ImagePositionPatient = [1, 0, 0, 0, 1, 0], [0, 0, z]
        ds.InstanceNumber = number
        ds.SOPInstanceUID = generate_uid()
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        ds.PixelData = (random.integers(0, 2000, (128, 128), np.int16) if pixels is None else pixels).tobytes()
        for key, value in fields.items():
            if value is None:
                delattr(ds, key)
            else:
                setattr(ds, key, value)
        path = tmp_path / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        ds.save_as(path)
        return path

    make.folder = tmp_path / "in"
    return make


@pytest.fixture
def make_photo(tmp_path):
    def make(name, gps=True, taken="2024:05:17 10:20:30", model="EOS R5", color=(200, 30, 30), size=(64, 48), folder="in"):
        image = Pillow.new("RGB", size, color)
        exif = Pillow.Exif()
        exif[0x010F], exif[0x0110], exif[0x013B] = "Canon", model, "Jan Nowak"
        details = exif.get_ifd(0x8769)
        if taken:
            details[0x9003] = taken
        details[0x829A] = 0.004
        if gps:
            place = exif.get_ifd(0x8825)
            place.update({1: "N", 2: (41.0, 53.0, 24.0), 3: "E", 4: (12.0, 29.0, 32.0)})
        path = tmp_path / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, exif=exif)
        return path

    make.folder = tmp_path / "in"
    return make
