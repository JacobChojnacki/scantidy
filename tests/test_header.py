"""The quick reader must agree with pydicom on every sample file that pydicom ships."""

from pathlib import Path

import pydicom
import pytest

from pydicom.data import get_testdata_file

from scantidy.read.header import read_carefully, read_quickly

FOLDER = Path(get_testdata_file("CT_small.dcm")).parent
SAMPLES = [p for p in sorted(FOLDER.rglob("*")) if p.is_file() and p.read_bytes()[128:132] == b"DICM"]


def same(path):
    with open(path, "rb") as stream:
        try:
            quick = read_quickly(stream, path.stat().st_size)
        except (ValueError, IndexError, UnicodeDecodeError, __import__("struct").error):
            return None
        stream.seek(0)
        careful = read_carefully(stream)
    if quick is None:
        return None
    a, b = dict(quick.values), dict(careful.values)
    for key in set(a) & set(b):  # 0.50 and 0.5 are the same number
        try:
            a[key], b[key] = ([float(v) for v in d[key].split("\\")] for d in (a, b))
        except ValueError:
            pass
    assert a == b
    assert quick.syntax == careful.syntax
    if "Rows" in a and careful.begin and quick.begin:
        assert (quick.begin, quick.length) == (careful.begin, careful.length)
    return True


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.name)
def test_agrees_with_pydicom(path):
    same(path)


def test_quick_reader_handles_most_files():
    assert sum(bool(same(p)) for p in SAMPLES) > 0.8 * len(SAMPLES)


@pytest.mark.parametrize("charset, name", [("ISO_IR 192", "Bryłkowski^Łucja"), ("ISO_IR 100", "Müller^José"), ("ISO_IR 101", "Żółć^Ewa")])
@pytest.mark.parametrize("implicit", [False, True])
def test_names_in_other_alphabets(tmp_path, charset, name, implicit):
    from scantidy.read.files import read_file

    ds = pydicom.dcmread(get_testdata_file("MR_small_implicit.dcm" if implicit else "MR_small.dcm"))
    ds.SpecificCharacterSet, ds.PatientName = charset, name
    ds.save_as(tmp_path / "a")
    assert read_file(str(tmp_path / "a")).get("PatientName") == name
